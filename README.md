# Knee-OA-Classification

Classification of knee radiographs into **Kellgren-Lawrence (KL) grades 0–4** using pretrained ResNet backbones (ResNet-18, ResNet-34, ResNet-50). The project uses **5-fold stratified cross-validation** and evaluates an ensemble of the five best models on an independent test set.

## Project Structure

```text
Knee-OA-Classification/
├── main.py                  # Training with 5-fold cross-validation
├── evaluate.py              # Ensemble evaluation
├── requirements.txt
├── README.md
├── data/
│   ├── 0/ ... 4/            # Radiographs grouped by KL grade
│   └── splits/              # Generated CSV splits
└── src/
    ├── args.py              # Command-line arguments
    ├── dataset.py           # Dataset and preprocessing
    ├── model.py             # ResNet classifier
    ├── split_data.py        # Test and CV split generation
    ├── trainer.py           # Training and validation
    └── utils.py             # Metrics, device selection, visualization
```

Training outputs and evaluation results are saved in `sessions/`, including model checkpoints, CSV reports, and plots.

## Requirements & Installation

- Python 3.11 or newer
- macOS, Linux, or Windows
- Optional: NVIDIA GPU (CUDA) or Apple Silicon (MPS)
- CPU training is also supported

Create a virtual environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Windows:** Activate the environment using `.venv\Scripts\activate` instead.

## Data Preparation

Place PNG radiographs in the corresponding class folders (`data/0/` to `data/4/`).

Generate the independent test set and five stratified train/validation splits:

```bash
python -m src.split_data
```

The script reserves **20% of the data for testing** and generates:

```text
data/splits/
├── test.csv
├── split_0_train.csv
├── split_0_val.csv
├── ...
├── split_4_train.csv
└── split_4_val.csv
```

Each CSV contains at least `path`, `name`, and `label`. Fixed random values ensure reproducible splits.

## Training

Start training with the default configuration:

```bash
python main.py
```

Or customize the configuration:

```bash
python main.py \
  -backbone resnet18 \
  -output_dir sessions \
  -split_dir data/splits \
  -epochs 20 \
  -batch_size 16 \
  -lr 1e-4 \
  -wd 1e-5
```

| Option | Default | Description |
|---|---:|---|
| `-backbone` | `resnet18` | `resnet18`, `resnet34`, or `resnet50` |
| `-output_dir` | `sessions` | Output directory |
| `-split_dir` | `data/splits` | Directory containing split CSVs |
| `-epochs` | `20` | Epochs per fold |
| `-batch_size` | `16` | `16`, `32`, `64`, or `128` |
| `-lr` | `1e-4` | `1e-5`, `1e-4`, or `1e-3` |
| `-wd` | `1e-5` | `1e-5` or `1e-7` |

**Training configuration:**
- Data augmentation and `WeightedRandomSampler`
- Cross-entropy loss and Adam optimizer
- Cosine annealing learning-rate scheduler
- Best checkpoint per fold selected by validation balanced accuracy

**Main outputs** (saved in `sessions/`):

- `best_model_split_<0-4>.pth`
- `cross_validation_results.csv`
- `loss_by_split.png`

## Test Evaluation

Evaluate the ensemble of the five best fold models on the independent test set:

```bash
python evaluate.py
```

Use matching options when evaluating a custom backbone or output directory:

```bash
python evaluate.py -backbone resnet18 -output_dir sessions -split_dir data/splits
```

**Evaluation outputs** (saved in `sessions/`):

| File | Contents |
|---|---|
| `results.csv` | Accuracy, balanced accuracy, macro-F1, ROC-AUC (OVR), macro average precision |
| `class_metrics.csv` | Precision, recall, F1, and support per KL class |
| `confusion_matrix.png` | Normalized confusion matrix |

## Image Preprocessing

- Load images as grayscale and convert them to RGB.
- Resize and convert images to tensors.
- Normalize using ImageNet means and standard deviations.
- Apply horizontal flipping and random rotations (up to 10°) during training.

#
*Aram Cheechow Peso*