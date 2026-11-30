import os
import pandas as pd
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
import numpy as np

from src.args import get_args
from src.dataset import myDataSet
from src.model import MyModel
from src.trainer import train_and_validate
from src.utils import get_device, plot_split_losses

device = get_device()
args = get_args()

os.makedirs(args.output_dir, exist_ok=True)

split_results = []
TOTAL_SPLITS = 5
print(f"Device: {device} \n")

split_progress = tqdm(range(TOTAL_SPLITS), desc="Split", unit="split")

for split in split_progress:
    split_progress.set_description(f"Split {split + 1}/{TOTAL_SPLITS}")

    # ------------------ 1. Load specific fold data ----------------------
    train_set = pd.read_csv(
        os.path.join(args.split_dir, f"split_{split}_train.csv")
    )
    val_set = pd.read_csv(
        os.path.join(args.split_dir, f"split_{split}_val.csv")
    )

    # ------------------ 2. From dataframe to Dataset ------------------
    train_dataset = myDataSet(train_set, augment=True)
    val_dataset = myDataSet(val_set)

    #  ------------------ 3. Create dataloaders ------------------
    class_counts = train_set["label"].value_counts()
    class_weights = 1.0 / np.sqrt(class_counts)
    sample_weights = train_set["label"].map(class_weights).to_numpy(copy=True)
    train_sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_dataset),
        replacement=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False
    )

    #  ------------------ 4. Create model, loss function, and optimizer ------------------
    model = MyModel(backbone=args.backbone).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    # ------------------ 5. Train and validate model ------------------
    result = train_and_validate(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        epochs=args.epochs,
        split=split,
        total_splits=TOTAL_SPLITS, 
        out_dir=args.output_dir
    )

    split_results.append(result)
    split_progress.set_postfix(
        best_val_balanced_accuracy=f"{result['best_val_balanced_accuracy']:.4f}"
    )

plot_split_losses(split_results, args.output_dir)

# ------------------ Save results of all folds ------------------
results_df = pd.DataFrame(split_results)

results_path = os.path.join(
    args.output_dir,
    "cross_validation_results.csv"
)

summary_df = results_df[
    [
        "split",
        "best_epoch",
        "best_val_loss",
        "best_val_accuracy",
        "best_val_balanced_accuracy",
        "best_val_macro_f1",
    ]
].rename(columns={
    "best_val_accuracy": "accuracy",
    "best_val_balanced_accuracy": "balanced_accuracy",
    "best_val_macro_f1": "macro_f1",
})
summary_df.to_csv(results_path, index=False)

# Summary
print(f"Results table saved: {results_path}")