# Project structure

This document classifies the existing folders without moving or deleting any
work. Keeping the current paths avoids breaking imports and configuration.

## Version-controlled project files

| Path | Purpose |
| --- | --- |
| `scripts/main_v1.py` | Current end-to-end training and TFLite export pipeline |
| `conf/main.json` | Selects the active base configuration and sweep |
| `conf/base_lstm.json` | Active data, preprocessing, model, and training settings |
| `conf/sweep/` | Hyperparameter grids |
| `conf/old_conf/` | Historical configurations kept for research provenance |
| `src/preprocessing/` | Sequence construction, windowing, filtering, and normalization |
| `src/model/` | LSTM, TCN, and other classifier implementations |
| `src/postprocessing/` | HMM, episode detection, plots, and post-processing metrics |
| `src/utils/` | Determinism, splitting, metrics, plots, and sweep generation |
| `scripts/` | Batch post-processing and export plotting utilities |
| `experiments/` | Standalone research experiments and their documentation |
| `export_tflite_cpu.py` | Standalone model conversion utility |
| `event_pipeline_hmm.py` | HMM event pipeline utility |

## Retained legacy entry points

The root scripts `main.py`, `main_hmm.py`, `main_lstm.py`, and
`main_sequential.py` have been left in place. They may capture earlier
experiments or specialized workflows and should only be archived or removed
after their behavior has been compared with `scripts/main_v1.py`.

## Local-only files

| Path or pattern | Contents | Why it is ignored by Git |
| --- | --- | --- |
| `data/` | Sensor datasets and backups | Large and potentially sensitive source data |
| `output/` | Per-run models and training records | Generated experiment artifacts |
| `mlruns/` | MLflow metadata and artifacts | Large local tracking store |
| `export_experiments/` | Exported plots and post-processing results | Generated results |
| `TimeseriesPlot/`, `viewer/` | Generated visual material/tools | Large local artifacts |
| `venv/` | Installed Python environment | Machine-specific and reproducible from requirements |
| `*.keras`, `*.h5`, `*.tflite` | Models and weights | Binary artifacts, often too large for normal Git |
| `*.pkl` | Serialized data and records | Binary, generated, and Python-version sensitive |
| `experiments/**/{results,synthetic_results,visualizations}/` | Research outputs | Regenerable tables and plots |

Ignoring a file does not delete it. These files remain available locally.

## Training flow

```text
conf/main.json
    -> conf/base_lstm.json + conf/sweep/lstm_grid.json
    -> data/dados_anotados.csv
    -> sequence construction and windowing
    -> optional filtering and normalization
    -> configurable Keras classifier training
    -> evaluation + MLflow logging
    -> output/<run-id>/{best_model.keras, training_records.pkl,
                       gesture_classifier.tflite}
```
