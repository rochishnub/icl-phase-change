## Files

- `snapshot_test.ipynb`: step-by-step walkthrough with the results. Start here.
- `snapshot_test.py`: runs the experiment.
- `analyze_snapshots.py`: prints the result tables and saves a figure.
- `results/C50_L5/`: saved logs and weight snapshots (50 classes, 5 labels, seeds 0-2).

## Run

```bash
python snapshot_test.py
```

```bash
python analyze_snapshots.py
```

Finished runs are skipped. Options are listed by `--help`, for example `--seeds 0 1 2 3 4`,
`--conditions A A_shared` or `--classes 200`.

It needs the same Python environment as the notebooks and `code/omniglot_resnet18_features.h5`.