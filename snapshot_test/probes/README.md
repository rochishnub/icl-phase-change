# Functional probes and report results

These files use the checkpoints and logs in `snapshot_test/results` for 50 classes, 5 or 15 labels, and training seeds 0, 1 and 2. No training is required. Run the commands from the repository root.

## Reproduce the 15-label table and figure

```bash
python snapshot_test/probes/summary.py
python snapshot_test/probes/plot.py
```

The summary uses the Python standard library. It checks the saved threshold crossings, frozen weights flag, starting losses and paired rankings, then prints the four-million-sequence loss table as LaTeX rows. The plot requires NumPy and Matplotlib. It writes `snapshot_results.pdf` in the current directory and replaces a file with that name if present.

## Inspect the saved measurements

- `functions.csv` contains the original evaluation batch (seed 12345). `functions_check.csv` uses a second batch (seed 55619) from the same distribution. Each batch has 1,000 sequences per label setting. Both use the same six trained models.
- `C_balanced` is the average accuracy at copying a forced label across the correct and distractor positions.
- `B_forced_all` measures how often the correct label receives a higher Layer 2 attention score after forcing all Layer 1 heads to attend from each label to its image. `B_forced_one` and `B_native` give the one-head and unforced variants.
- `A_prev` is the highest head mean for attention from the second label to its preceding image. The highest-scoring head can change across checkpoints.
- `order.csv` gives the first checkpoint where each measure reaches a selected fraction of its initial-to-final change and stays above or at that level at every later checkpoint. Ties leave the order unresolved at that resolution. For the report, filter to `labels=15`, `eval_seed=12345` and `B_probe=B_forced_all`. The threshold sweep is exploratory.

## Recompute the measurements from saved checkpoints

Use the snapshot test environment with PyTorch, NumPy, h5py, SciPy and Matplotlib. The probe reads the saved checkpoints, base logs, `code/clamping.ipynb` and the Omniglot feature file. Use a fresh output folder for each rerun because the probe refuses to overwrite a CSV. In PowerShell, run

```powershell
$run = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
python snapshot_test/probes/snapshot_functions.py --out "$run/functions.csv"
python snapshot_test/probes/snapshot_functions.py --eval-seed 55619 --out "$run/functions_check.csv"
Copy-Item -LiteralPath snapshot_test/probes/order.py -Destination $run.FullName
python "$run/order.py"
```

The order script reads both CSVs from its own directory and writes `order.csv` there. The commands above preserve the committed measurements.

