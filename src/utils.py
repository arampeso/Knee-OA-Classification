import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
import torch
import matplotlib.pyplot as plt
import os

def get_device():
    """ Returns the appropriate device (CPU, CUDA, or MPS) based on availability. """
    if torch.backends.mps.is_available():
        device = torch.device("mps")

    elif torch.cuda.is_available():
        device = torch.device("cuda")
        
    else:
        device = torch.device("cpu")

    return device

def plot_split_losses(split_results, out_dir):
    """Save train and validation loss curves for all splits in one figure."""
    if not split_results:
        raise ValueError("Cannot plot losses without split results.")

    columns = min(3, len(split_results))
    rows = (len(split_results) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(5 * columns, 4 * rows),
        squeeze=False,
    )

    for axis, result in zip(axes.flat, split_results):
        history = result["history"]
        epochs = range(1, len(history["train_loss"]) + 1)
        axis.plot(epochs, history["train_loss"], label="Train loss")
        axis.plot(epochs, history["val_loss"], label="Validation loss")
        axis.set(
            xlabel="Epoch",
            ylabel="Loss",
            title=f"Split {result['split'] + 1}",
        )
        axis.legend()

    for axis in axes.flat[len(split_results):]:
        axis.set_visible(False)

    fig.suptitle("Training and Validation Loss by Split")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "loss_by_split.png"))
    plt.close(fig)


def save_confusion_matrix(labels, predictions, class_names, output_path):
    matrix = confusion_matrix(
        labels,
        predictions,
        labels=np.arange(len(class_names)),
        normalize="true",
    ) * 100
    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(
        matrix,
        interpolation="nearest",
        cmap="Blues",
        vmin=0,
        vmax=100,
    )
    figure.colorbar(image, ax=axis, label="Percentage (%)")
    axis.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title="Normalized Test Set Confusion Matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                f"{matrix[row, column]:.1f}%",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > 50 else "black",
            )

    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def compute_metrics(labels, probs):
    """
    Computes balanced accuracy, ROC-AUC and average precision.
    labels: (N,) int array, probs: (N, C) softmax probabilities.
    """
    preds = probs.argmax(axis=1)
    bal_acc = balanced_accuracy_score(labels, preds)

    preds = probs.argmax(axis=1)
    bal_acc = balanced_accuracy_score(labels, preds)

    onehot = np.eye(probs.shape[1])[labels]
    auc = roc_auc_score(labels, probs, multi_class="ovr")
    ap = average_precision_score(onehot, probs, average="macro")

    return bal_acc, auc, ap