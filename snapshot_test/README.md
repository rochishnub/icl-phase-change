# Snapshot experiments

The primary experiment uses 15 labels. The five-label [walkthrough](snapshot_test.ipynb) illustrates the earlier setup. Step 4 of that notebook trains a short example. To inspect the saved results without training, use the commands below from the repository root.

```bash
python snapshot_test/probes/summary.py
python snapshot_test/probes/plot.py
python snapshot_test/analyze_snapshots.py --labels 15
python snapshot_test/analyze_snapshots.py --labels 5
```

The first two commands reproduce the main table and figure. The last two write `summary.txt` and `snapshot_test.png` under the selected results directory. Their threshold times are supplementary. A run that misses a threshold by its stopping time may still improve with further training.

## Saved runs

All runs use 50 classes and training seeds 0, 1 and 2. The continuation budgets exclude the original training sequences.

| Labels | Base training | Continuation conditions | Sequences per continuation |
| --- | ---: | --- | ---: |
| 5 | 2M | A, B, C, A_shared, B_shared, C_shared, all | 1M |
| 15 | 4M | A, B, C, freeze_A, freeze_B, freeze_C, ABC | 4M |
| 15 | 4M | shared, A_shared, B_shared, C_shared, all | 6M |

- A is Layer 1. B is the Layer 2 query and key projections. C is the Layer 2 value and output projections, final normalization and classifier.
- The shared group contains both embeddings and the Layer 2 input normalization. `ABC` freezes this group. `all` updates every parameter.
- Both settings restart at initialization, plateau start, midpoint and plateau end. The fifth restart is the final trained model for five labels and the 75% point for fifteen labels.
- `results/C50_L5/` and `results/C50_L15/` contain per-run JSON logs and saved base checkpoints. See [probes](probes/README.md) to recompute the functional measures from those checkpoints.

## Training from scratch

The runner reads `code/clamping.ipynb` and `code/omniglot_resnet18_features.h5`. Use a fresh output directory to preserve the included results. The following examples use two CPU workers. They run the full experiments and can take considerable time.

```bash
python snapshot_test/snapshot_test.py --out snapshot_rerun --workers 2 --labels 5 --conditions A B C A_shared B_shared C_shared all
python snapshot_test/snapshot_test.py --out snapshot_rerun --workers 2 --labels 15 --base-sequences 4000000 --onward-sequences 4000000 --onward-eval-every 5000 --snapshots init plateau_start plateau_mid plateau_75 plateau_end --conditions A B C freeze_A freeze_B freeze_C ABC
python snapshot_test/snapshot_test.py --out snapshot_rerun --workers 2 --labels 15 --stage onward --onward-sequences 6000000 --onward-eval-every 5000 --snapshots init plateau_start plateau_mid plateau_75 plateau_end --conditions shared A_shared B_shared C_shared all
```

The third command reuses the base checkpoints from the second. For more options run `python snapshot_test/snapshot_test.py --help`. To analyze a new run pass the same `--out` directory to `analyze_snapshots.py`.
