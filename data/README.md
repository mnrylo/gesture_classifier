# Dataset location

Dataset files are intentionally not committed to Git. The active configuration
expects `dados_anotados.csv` in this directory.

From the current preprocessing and configuration, the dataset must include:

- an index column (the CSV is loaded with `index_col=0`);
- a `Hash` column identifying trials/samples;
- a gesture label column compatible with the preprocessing pipeline;
- `acc_x`, `acc_y`, `acc_z`, `gyr_x`, `gyr_y`, and `gyr_z` sensor columns.

Keep private or participant-derived data in approved storage. A new collaborator
must obtain the dataset separately and place it at:

```text
data/dados_anotados.csv
```

If the filename or location changes, update the `io` section of
`conf/base_lstm.json`.

