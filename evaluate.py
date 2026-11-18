from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from src.args import get_args
from src.dataset import myDataSet
from src.model import MyModel
from src.utils import compute_metrics, get_device


def evaluate_ensemble(models, test_loader, device):
    """Evaluate an ensemble by averaging model probabilities on the test set."""
    if not models:
        raise ValueError("At least one model is required for evaluation.")

    for model in models:
        model.eval()

    all_labels, all_probs = [], []

    with torch.no_grad():
        for batch in test_loader:
            inputs = batch["xray"].to(device)
            labels = batch["target"].to(device)

            model_probs = [
                torch.softmax(model(inputs), dim=1)
                for model in models
            ]
            probs = torch.stack(model_probs).mean(dim=0)

            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    labels = np.concatenate(all_labels)
    probs = np.concatenate(all_probs)
    predictions = probs.argmax(axis=1)
    balanced_accuracy, auc, average_precision = compute_metrics(labels, probs)

    metrics = {
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": f1_score(labels, predictions, average="macro"),
        "roc_auc_ovr": auc,
        "average_precision_macro": average_precision,
    }
    return metrics, labels, probs


def save_confusion_matrix(labels, predictions, class_names, output_path):
    matrix = confusion_matrix(
        labels,
        predictions,
        labels=np.arange(len(class_names)),
    )
    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title="Test Set Confusion Matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    threshold = matrix.max() / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )

    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def main():
    args = get_args()
    device = get_device()
    output_dir = Path(args.output_dir)
    model_files = sorted(output_dir.glob("best_model_split_*.pth"))
    if not model_files:
        raise FileNotFoundError(
            f"No split checkpoints found in {output_dir}. Train the model first."
        )

    test_set = pd.read_csv(Path(args.split_dir) / "test.csv")
    test_loader = DataLoader(
        myDataSet(test_set),
        batch_size=args.batch_size,
        shuffle=False,
    )

    models = []
    for model_file in model_files:
        model = MyModel(backbone=args.backbone, pretrained=False).to(device)
        model.load_state_dict(
            torch.load(model_file, map_location=device, weights_only=True)
        )
        models.append(model)

    metrics, labels, probs = evaluate_ensemble(models, test_loader, device)
    predictions = probs.argmax(axis=1)
    class_ids = np.arange(probs.shape[1])
    class_names = [f"KL {class_id}" for class_id in class_ids]
    metrics["model"] = f"ensemble_{len(models)}"

    results = pd.DataFrame([metrics]).set_index("model")
    results_path = output_dir / "results.csv"
    results.to_csv(results_path)
    print(f"Ensemble evaluation results saved to {results_path}")
    print(results.to_string(float_format=lambda value: f"{value:.4f}"))

    precision, recall, class_f1, support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=class_ids,
        zero_division=0,
    )
    class_metrics = pd.DataFrame({
        "class_name": class_names,
        "precision": precision,
        "recall": recall,
        "f1": class_f1,
        "support": support,
    })
    class_metrics_path = output_dir / "class_metrics.csv"
    class_metrics.to_csv(class_metrics_path, index=False)
    print(f"Per-class metrics saved to {class_metrics_path}")

    confusion_matrix_path = output_dir / "confusion_matrix.png"
    save_confusion_matrix(
        labels,
        predictions,
        class_names,
        confusion_matrix_path,
    )
    print(f"Confusion matrix saved to {confusion_matrix_path}")


if __name__ == "__main__":
    main()
