# Induction head learning dynamics

CSCI 567 course project on Singh et al. (ICML 2024), [*What needs to go right for an induction head?*](https://proceedings.mlr.press/v235/singh24c.html)

Team: Rochishnu Banerjee, Jianzhang (Jason) Chen, Ryan Yang, Spencer Levine.

The paper trains a small transformer on an in-context learning task. The training loss sits on a plateau,
then drops sharply (a "phase change") once an induction head forms. The paper splits the induction head into
three subcircuits and argues that the phase change happens because all three must be learned together:

- **A**: a layer-1 head that attends from each label to the image before it (previous-token head).
- **B**: a layer-2 head that matches the query image to the right context item.
- **C**: the copy step, which moves that item's label to the output.

This repository rebuilds the setup from scratch in PyTorch, reproduces the paper's main figures, and adds
one new experiment and its analysis.

## Repository layout

```
data/            Omniglot images, ResNet18 features, and the notebook that makes them
reproduction/    Notebooks that reproduce the paper's Figures 3, 6 and 8, with saved logs and figures
experiment/      Our plateau snapshot experiment: freeze subcircuits mid-training and keep training
analysis/        Functional probes, learning-order analysis, and the report table and figure
```

## The task and the data (`data/`)

Each training example is a 2-way, 1-shot problem made of five tokens:

```
[image of q] [label] [image of d] [label] [query image of q]
```

The model must output the label paired with the image of the same character as the query. Labels are
re-drawn for every sequence, so the answer can only be found in the context.

- Images are Omniglot characters (`data/images/`).
- Each image is encoded once by a frozen ImageNet ResNet18 (512-d features). Training uses only these
  features.
- [`data/data.ipynb`](data/data.ipynb) cleans the image folder names and writes
  `data/omniglot_resnet18_features.h5`. The features file is included, so this step can be skipped.
- Default setting: 50 training classes, 100 test classes, 5 labels. 8 of the 10 label pairs are used for
  training and 2 are held out.

## Reproduction (`reproduction/`)

All three notebooks share the same data pipeline and model:

- A 2-layer attention-only transformer: d_model 64, 8 heads, rotary positions, causal mask, pre-LayerNorm.
- Adam with learning rate 1e-5 and batch size 32.
- The x-axis is the number of training sequences seen, as in the authors' code.

| Notebook | Paper figure | What it does |
|---|---|---|
| [`reproduce.ipynb`](reproduction/reproduce.ipynb) | Fig. 3 | Normal training: the loss plateau at log 2, the phase change, and the induction strength of each layer-2 head. Writes `log_seed0.json` and `figures/fig3_seed0.png`. |
| [`clamping.ipynb`](reproduction/clamping.ipynb) | Fig. 6 | Subcircuit clamping. During training, chosen subcircuits are replaced by their ideal versions so that only the rest can learn. Covers all seven cases (A, B, C, AB, AC, BC, ABC free to learn), for 50/100/200 classes and 5/10/15 labels. Includes a gradient check showing that clamped weights get no gradient, and a sensitivity check for the ideal-matcher temperature β. Logs are in `clamp_logs/`; figures are `figures/fig6_seed0*.png`. |
| [`figure8_clamping.ipynb`](reproduction/figure8_clamping.ipynb) | Fig. 8 | Clamps chosen layer-1 heads to attend exactly to the previous token: none, head 2, head 6, heads 1, 2 and 5, or all layer-1 heads. Three seeds. Logs are in `figure8_results/`; the figure is `figures/figure8_pytorch_3seeds.png`. |

![Figure 3 reproduction](reproduction/figures/fig3_seed0.png)
![Figure 6 reproduction](reproduction/figures/fig6_seed0.png)

The two clamping notebooks read saved logs when they exist and train only the runs that are missing. A normal
1M-sequence run takes about 3 minutes on a 4-core CPU.

## Experiment (`experiment/`)

The paper measures checkpoints of a normal run but never continues training from them. This experiment
does:

1. Train normally and save snapshots: before training, at the start, middle, 75% point and end of the
   plateau, and after training.
2. From each snapshot, continue training with only some weight groups allowed to change.
   - Groups: A (layer 1); B (layer-2 query and key); C (layer-2 value and output, final LayerNorm,
     unembedding); shared (the embeddings).
   - Conditions include training one group alone, freezing one group, and controls that freeze nothing.
3. Compare how quickly each condition leaves the plateau.

The main runs use 50 classes, 15 labels and three seeds; a 5-label pilot is also included.

- [`snapshot_test.py`](experiment/snapshot_test.py) runs the experiment. It loads the model, sampler and
  forward passes from `reproduction/clamping.ipynb`, so there is only one copy of that code.
- [`snapshot_test.ipynb`](experiment/snapshot_test.ipynb) walks through the 5-label pilot step by step.
- [`analyze_snapshots.py`](experiment/analyze_snapshots.py) summarizes a results folder.
- Saved logs and checkpoints are in `experiment/results/`.

Settings and the commands to rerun from scratch are in [experiment/README.md](experiment/README.md).

## Analysis (`analysis/`)

Analysis of the saved experiment checkpoints. No training is needed.

- [`snapshot_functions.py`](analysis/snapshot_functions.py) measures A, B and C separately at every
  snapshot (functional probes). It writes `functions.csv`; `functions_check.csv` repeats this on a second
  evaluation batch.
- [`order.py`](analysis/order.py) finds when each probe reaches a given fraction of its final change, which
  gives the order in which the subcircuits develop. It writes `order.csv`.
- [`summary.py`](analysis/summary.py) checks the saved results and prints the report's loss table.
- [`plot.py`](analysis/plot.py) draws the report figure (`snapshot_results.pdf`).

Details are in [analysis/README.md](analysis/README.md).

## Setup

Python 3.10 or newer with:

```bash
pip install torch numpy h5py matplotlib scipy jupyter
```

`data/data.ipynb` also needs `torchvision`, `pillow` and `tqdm`. Run each notebook from its own folder.
Run the scripts from the repository root, for example:

```bash
python analysis/summary.py
```

```bash
python analysis/plot.py
```

```bash
python experiment/analyze_snapshots.py --labels 15
```

## Reference

Aaditya K. Singh, Ted Moskovitz, Felix Hill, Stephanie C. Y. Chan, Andrew M. Saxe. *What needs to go right
for an induction head? A mechanistic study of in-context learning circuits and their formation.* ICML 2024.
The authors' JAX code is at [aadityasingh/icl-dynamics](https://github.com/aadityasingh/icl-dynamics).
