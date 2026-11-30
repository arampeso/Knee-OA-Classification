import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm 
from src.args import get_args
from src.utils import compute_metrics

args = get_args()

def validate_model(model, val_loader, criterion, device):
    """ 
    Validates the model on the validation set and returns:
    Loss, balanced accuracy, ROC-AUC and average precision.
    """
    model.eval()
    running_loss = 0.0
    all_labels, all_probs = [], []

    with torch.no_grad():
        for batch in val_loader:
            inputs = batch["xray"].to(device)
            labels = batch["target"].to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            all_labels.append(labels.cpu().numpy())
            all_probs.append(torch.softmax(outputs, dim=1).cpu().numpy())

    val_loss = running_loss / len(val_loader)
    labels = np.concatenate(all_labels)
    probs = np.concatenate(all_probs)
    bal_acc, auc, ap = compute_metrics(labels, probs)
    predictions = probs.argmax(axis=1)
    accuracy = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average="macro")

    return val_loss, bal_acc, auc, ap, accuracy, macro_f1


def train_and_validate(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        device,
        scheduler=None,
        epochs=args.epochs,
        split=0,
        total_splits=5,
        out_dir="sessions"
):
    """ 
    Trains and validates the model each epoch and saves the best model.
    """
    os.makedirs(out_dir, exist_ok=True)

    history = {
        "train_loss": [], "val_loss": [],
        "train_bal_acc": [], "val_bal_acc": [],
        "train_auc": [], "val_auc": [],
        "train_ap": [], "val_ap": [],
    }
    best_val_balanced_accuracy = float("-inf")
    best_val_loss = float("inf")
    best_epoch = 0
    best_val_accuracy = None
    best_val_macro_f1 = None
    latest_val_loss = None
    epoch_progress = tqdm(
        range(epochs),
        desc="Epoch",
        leave=False,
        position=1,
    )

    for epoch in epoch_progress:
        model.train()
        running_loss = 0.0
        all_labels, all_probs = [], []

        for batch_index, batch in enumerate(train_loader):
            inputs = batch["xray"].to(device)
            labels = batch["target"].to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            all_labels.append(labels.cpu().numpy())
            all_probs.append(torch.softmax(outputs, dim=1).detach().cpu().numpy())

            epoch_progress.set_postfix(
                train_loss=f"{running_loss / (batch_index + 1):.4f}",
                val_loss=(
                    f"{latest_val_loss:.4f}"
                    if latest_val_loss is not None
                    else "pending"
                ),
            )

        train_loss = running_loss / len(train_loader)
        train_bal_acc, train_auc, train_ap = compute_metrics(
            np.concatenate(all_labels), np.concatenate(all_probs)
        )

        val_loss, val_bal_acc, val_auc, val_ap, val_accuracy, val_macro_f1 = validate_model(
            model, val_loader, criterion, device
        )
        latest_val_loss = val_loss

        for key, value in zip(
                history.keys(),
                [train_loss, val_loss, train_bal_acc, val_bal_acc,
                 train_auc, val_auc, train_ap, val_ap]
        ):
            history[key].append(value)

        epoch_progress.set_postfix(
            train_loss=f"{train_loss:.4f}",
            val_loss=f"{val_loss:.4f}",
        )

        if val_bal_acc > best_val_balanced_accuracy:
            best_val_balanced_accuracy = val_bal_acc
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_val_accuracy = val_accuracy
            best_val_macro_f1 = val_macro_f1
            torch.save(model.state_dict(), os.path.join(out_dir, f"best_model_split_{split}.pth"))

        if scheduler is not None:
            scheduler.step()

    return {
        "split": split,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_accuracy": best_val_accuracy,
        "best_val_balanced_accuracy": best_val_balanced_accuracy,
        "best_val_macro_f1": best_val_macro_f1,
        "history": history
    }