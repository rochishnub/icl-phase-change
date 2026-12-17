# Induction head learning dynamics

CSCI 567 project on [Singh et al. (ICML 2024)](https://proceedings.mlr.press/v235/singh24c.html). We test when copying, matching and routing develop and which weights most affect learning late in the loss plateau.

## Reproduce the main results

Run from the repository root. The table uses only the Python standard library. The figure uses NumPy and Matplotlib and writes `snapshot_results.pdf` in the current directory. Both commands read saved results without training a model.

```bash
python snapshot_test/probes/summary.py
python snapshot_test/probes/plot.py
```

The main comparison uses 50 classes, 15 labels and three training seeds. For the five-label comparison, full experiment settings and saved outputs, see [Snapshot experiments](snapshot_test/README.md). The [functional probe instructions](snapshot_test/probes/README.md) cover the second evaluation batch and the learning-order analysis.

## Code and data

- [Loss and induction strength](code/reproduce.ipynb) reproduces Figure 3.
- [Subcircuit clamping](code/clamping.ipynb) reproduces Figure 6. The snapshot runner also loads the model, sampler and forward passes from this notebook.
- [Feature extraction](code/data.ipynb) prepares Omniglot features. The saved `code/omniglot_resnet18_features.h5` is included, so this step can be skipped.

The training code uses Python 3.10, PyTorch, NumPy, h5py and Matplotlib. The clamping notebook also uses SciPy. Run the notebooks in `code/` from that directory. Only feature extraction needs torchvision.
