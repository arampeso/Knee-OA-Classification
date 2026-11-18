# Knee-OA-Classification
AI Theme III: Knee OA Classification

## Setup

Create and activate a virtual environment, then install the project dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Generate the stratified train/validation splits and test set with:

```bash
python -m src.split_data
```

The generated CSV files are saved in `data/splits/`.

## Training

Run cross-validation with:

```bash
python main.py
```

After all folds finish, their train and validation loss curves are saved in one
figure at `sessions/loss_by_split.png`.

## Evaluation

After training, evaluate the test set using the saved split checkpoints:

```bash
python evaluate.py
```

The ensemble metrics, per-class metrics, and confusion matrix are saved in the
training output directory (`sessions/` by default).
