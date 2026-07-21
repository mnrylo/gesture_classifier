# Data and model artifacts

Git is the source-code record for this project, not the only backup. The local
datasets and experiment artifacts are excluded from Git but are not removed.

## Important local artifact groups

- `data/`: annotated input data and backups.
- `output/`: per-experiment checkpoints, records, and TFLite models.
- `mlruns/`: MLflow experiment history and its artifact copies.
- `export_experiments/`: exported plots and post-processing results.
- Root-level `*.keras`, `*.h5`, `*.tflite`, and `*.pkl` files: selected models,
  weights, and serialized records.

## Recommended publication workflow

1. Back up irreplaceable data and results outside this folder.
2. Publish the source repository using the included `.gitignore`.
3. Record the checksum and provenance of any model used in a paper or release.
4. Publish selected models through GitHub Releases, Git LFS, MLflow, or another
   artifact store rather than normal Git history.
5. Document how collaborators can obtain the dataset; do not publish participant
   or sensitive sensor data without the appropriate permission.

Example checksum command:

```bash
sha256sum path/to/model.keras
```

The checksum can be committed to Git even when the model itself is stored
elsewhere.

