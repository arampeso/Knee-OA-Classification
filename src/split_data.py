from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from main import TOTAL_SPLITS

DATA_DIR = Path("data")
CSV_DIR = Path("splits")
CSV_DIR.mkdir(parents=True, exist_ok=True)

# 1. Collect images and labels
rows = []

for label in range(5):
    class_dir = DATA_DIR / str(label)

    for image_path in class_dir.rglob("*"):
        if image_path.is_file():
            rows.append({
                "path": str(image_path),
                "name": image_path.name,
                "label": label
            })

df = pd.DataFrame(rows)

if df.empty:
    raise ValueError("No files found data.")

print("Total images:", len(df))
print("\nImages per class:")
print(df["label"].value_counts().sort_index())

# 2. Split off 20% as an independent test set
dev_df, test_df = train_test_split(
    df,
    test_size=0.20,
    stratify=df["label"],
    random_state=59
)

# Save test dataset
test_df.to_csv(CSV_DIR / "test.csv", index=False)

print("\nTest set class distribution:")

test_distribution = pd.DataFrame({
    "Count": test_df["label"].value_counts(),
    "Percentage": (
        test_df["label"].value_counts(normalize=True) * 100
    ).round(2)
}).sort_index()

test_distribution.index.name = "Class"
print(test_distribution)

print("\nDevelopment images:", len(dev_df))
print("Test images:", len(test_df))


# 3. Create 5 stratified folds from development data only
skf = StratifiedKFold(
    n_splits=TOTAL_SPLITS,
    shuffle=True,
    random_state=59
)

dev_df = dev_df.reset_index(drop=True)

for split, (train_idx, val_idx) in enumerate(
    skf.split(dev_df["path"], dev_df["label"])
):
    train_df = dev_df.iloc[train_idx]
    val_df = dev_df.iloc[val_idx]

    train_df.to_csv(
        CSV_DIR / f"split_{split}_train.csv",
        index=False
    )

    val_df.to_csv(
        CSV_DIR / f"split_{split}_val.csv",
        index=False
    )


    # Print class distribution for this split
    print(f"\n{'=' * 50}")
    print(f"Split {split}")
    print(f"{'=' * 50}")

    distribution = pd.DataFrame({
        "Train_Count": train_df["label"].value_counts(),
        "Val_Count": val_df["label"].value_counts()
    }).fillna(0).astype(int)

    distribution = distribution.reindex(range(TOTAL_SPLITS), fill_value=0)
    distribution.index.name = "Class"

    distribution["Train_%"] = (
        distribution["Train_Count"] / len(train_df) * 100
    ).round(2)

    distribution["Val_%"] = (
        distribution["Val_Count"] / len(val_df) * 100
    ).round(2)

    print(distribution)
    print(f"\nTrain total: {len(train_df)}")
    print(f"Validation total: {len(val_df)}")


    print(
        f"Split {split}: "
        f"{len(train_df)} training, "
        f"{len(val_df)} validation images"
    )

print("\nAll splits and test set saved successfully!")