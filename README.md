# Gesture Classifier Model

This project trains neural-network classifiers to recognize gestures from
inertial sensor time series. The current training entry point is
[`scripts/main_v1.py`](scripts/main_v1.py). It builds composite gesture sequences, creates
overlapping windows, trains a configurable Keras model, evaluates test data,
logs the run with MLflow, and exports the best model to TensorFlow Lite.

## Gesture labels

The training pipeline uses five labels (`G1` through `G5`). In the current
sequence definition, `G5` is used between the four target gestures.

## Repository layout

```text
.
├── conf/               # Active, sweep, and archived JSON configurations
├── src/                # Preprocessing, models, metrics, and post-processing
├── scripts/            # Training entry point and other utilities
├── experiments/        # Additional research experiments
├── data/               # Local datasets (not committed)
├── output/             # Generated training artifacts (not committed)
├── mlruns/             # Local MLflow tracking store (not committed)
├── docs/               # Project and artifact documentation
└── requirements.txt    # Python dependencies
```

See [`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md) for a more
detailed map, including legacy scripts and generated artifacts.

## Requirements

- Python 3.10 is the version used by the existing local environment.
- The dependencies listed in `requirements.txt`.
- Enough memory and disk space for the selected dataset and sweep.

The main script currently disables CUDA and runs TensorFlow on the CPU.

## Setup

Create a fresh virtual environment instead of committing the existing `venv/`:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Place the dataset in `data/`. By default, the active configuration expects:

```text
data/dados_anotados.csv
```

The required data format is summarized in [`data/README.md`](data/README.md).

## Configuration

`scripts/main_v1.py` starts from [`conf/main.json`](conf/main.json):

- `base_config` points to the base experiment configuration.
- `sweep_config` points to the parameter grid.
- `conf/base_lstm.json` defines input/output paths, sensor features,
  preprocessing, model architecture, and training parameters.

The current input features are accelerometer and gyroscope axes:
`acc_x`, `acc_y`, `acc_z`, `gyr_x`, `gyr_y`, and `gyr_z`.

## Run training

Run commands from the repository root because configuration paths are relative:

```bash
python scripts/main_v1.py
```

Each sweep run receives a UUID. Generated files are written under
`output/<run-uuid>/`, while MLflow metadata is stored in `mlruns/` by default.
A run includes the best Keras checkpoint, serialized training records, and a
TensorFlow Lite export.

To inspect local MLflow runs:

```bash
mlflow ui --backend-store-uri ./mlruns
```

## Data and artifact policy

Datasets, virtual environments, MLflow runs, generated outputs, and trained
model binaries are intentionally excluded from Git. They remain on the local
machine; `.gitignore` only prevents Git from adding them. Before publishing,
store important large artifacts in a separate backup or an artifact service.
See [`docs/ARTIFACTS.md`](docs/ARTIFACTS.md).

## Reproducibility notes

The base configuration uses seed `42`, and the code enables deterministic
TensorFlow operations. Exact reproduction can still depend on the operating
system, CPU instructions, dependency versions, and the unchanged input data.

## Status

This is a research codebase. `main.py`, `main_hmm.py`, `main_lstm.py`, and
`main_sequential.py` are retained as earlier or specialized entry points;
`scripts/main_v1.py` is the current main script.
