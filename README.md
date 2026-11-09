# icl-phase-change

CSCI 567 final project on Singh et al. (ICML 2024), *What needs to go right for an induction head?*

- `paper.pdf`, `project-guidelines.pdf`, `abstract.pdf`: the paper, the course guidelines, and our topic submission.
- `PLAN.md`: working plan (claim, weak points, alternative hypothesis, experiments).
- `notebooks/01_dataset_walkthrough.ipynb`: the dataset and task used in the paper, rebuilt from the authors' code.

## Running the notebooks

```bash
pip install numpy h5py matplotlib jupyter
jupyter lab notebooks/
```

The first notebook downloads the authors' precomputed Omniglot/ResNet18 features (16 MB) into `data/`
(git-ignored). JAX is optional: install it to compute the paper's exact held-out label pairs. To also
cross-check against the authors' sampler, clone their repo next to this one:

```bash
git clone https://github.com/aadityasingh/icl-dynamics.git ../icl-dynamics
```

For training runs, use the authors' environment (see their `setup.md`): Python 3.10, JAX 0.4.26, NumPy < 2.
