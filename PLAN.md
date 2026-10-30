# Project plan: Singh et al. (ICML 2024), "What needs to go right for an induction head?"

This is a working proposal for the team to discuss, not report text. The course rules say the
report's analysis and conclusions must be our own, and that we must disclose AI use in the appendix.
This plan was drafted with Claude, so we should disclose that.

## 1. Sharpen the central claim

**Our Oct 9 abstract needs three fixes:**

- The plateau followed by a sudden drop is a saddle escape in the *training* loss. It is not double
  descent, which is about *test* error as model capacity grows. We should drop that analogy.
- The paper's three subcircuits are not "attention, matching, copying". They are:
  - **A:** the previous-token head, which attends to the previous token and copies it forward (Steps 1–2).
  - **B:** the induction head's QK match (Steps 3qk and 4).
  - **C:** the copy path from the label into the output (Steps 3v and 5).
- The paper's mechanism is not "every task crosses a threshold". It is a *multiplicative*
  interaction, like the toy loss (abc − a\*b\*c\*)² in Section 4.2 and Appendix F. Small factors
  slow each other's gradients, which causes the plateau.

**Proposed one-sentence claim.**
- *What:* in a 2-layer attention-only transformer trained on a 2-way, 1-shot Omniglot task, the
  induction circuit forms in a sudden phase change.
- *Why:* three subcircuits (A, B, C) interact multiplicatively. Each one learns smoothly
  (exponentially) when isolated.
- *Corollary (Section 5):* changes in the data shift the timing of the phase change by slowing a
  specific subcircuit. More classes slow B. More labels slow C.

**Load-bearing evidence:** Fig. 5b (the clamping curves), Fig. 5a (the toy model), Fig. 6 (data
dependence), and Fig. 10 (clamping vs. progress measures).

## 2. Weak points (seeds for the alternative hypothesis)

1. **"Smooth" vs. "phase change" is judged by eye.** There is no quantitative criterion such as
   plateau length or transition width. The main figures use one initialization seed. Appendix I
   says the other seeds agree "qualitatively", and only in notebooks. It also says Fig. 6
   reproduces only "across most seeds".
2. **The clamps are not neutral.** Each clamp also changes what is being learned:
   - The copy clamp sets the output logits equal to L2H3's attention logits. That bypasses W_V,
     W_O, the unembedding and LayerNorm.
   - The Layer-1 clamp separates the superimposed residual stream. Appendix D.1.2 admits this
     makes the task easier.

   Every clamp also shortens the chain of learned factors between the input and the loss. That
   alone could remove a saddle, whether or not the removed piece is a meaningful subcircuit.
3. **Fig. 6 is a qualitative attribution.** It shows three values per data property and no test
   that the isolated subcircuit timescales *predict* the full model's timing. Changing the number
   of labels L also changes the softmax size and initial loss (log L), and the dataset size grows
   as 1.6·C(C−1)·L(L−1). These are confounds.
4. **Narrow settings.** The clamps use one head (L2H3), one optimizer and LR (Adam at a constant
   1e-5), one initialization scale and one task.

## 3. Alternative hypothesis (primary candidate)

**H_alt: a generic saddle, not specific subcircuits.** The plateau comes from composing several
learned maps that start small (the depth of the multiplicative path). It is not caused by the A/B/C
decomposition specifically. Under H_alt:

- Clamps look smooth because they shorten the chain, not because they isolate the "right" pieces.
- The data-dependent delays in Fig. 6 come from global optimization effects, such as output
  softmax size, rather than from slowing B or C specifically.

H_alt is consistent with everything the paper reports: every clamp in Fig. 5b removes multiplicative
factors, and Fig. 6 only shows correlated shifts.

The weaker alternatives are useful as controls:

- **Noise:** the Fig. 6 orderings sit within seed-to-seed variation.
- **Clamp artifact:** a different but equally valid implementation of the same clamp would not
  give a smooth curve.

## 4. Discriminating experiment

**Speed up one subcircuit at a time, without clamping.** We use per-parameter-group learning-rate
multipliers (Adam, so this changes each group's speed directly):

| Group | Parameters |
| --- | --- |
| A | Layer-1 QK and OV |
| B | L2 W_Q and W_K |
| C | L2 W_V and W_O, plus the unembedding |

We cross this with the paper's own data manipulations. That gives a 3×3 design:

- **Data:** default (C=50, L=5); more labels (L=15); more classes (C=200).
- **LR boost:** none, B×k, or C×k, for k ∈ {2, 4}.

We use 5 initialization seeds per cell. The outcome is the phase-change time T, defined as the step
where the loss crosses (log 2)/2, and the transition width.

| | If the paper is right | If H_alt is right |
| --- | --- | --- |
| Boost C under L=15 | Removes most of the L-induced delay | Shortens T by about the same as in the default setting |
| Boost B under C=200 | Removes most of the C-induced delay | Same as above |
| Cross terms (boost B under L=15, boost C under C=200) | Little rescue (a crossover interaction) | Rescue comparable to the matched boost (no interaction) |
| Isolated timescales vs. full T | The toy model's a·b·c form predicts T from τ_A, τ_B and τ_C | Prediction fails; T tracks something global, such as the number of factors or the initial loss |

This design also answers the questions from our abstract:

- Is one subcircuit the bottleneck?
- Can we predict or control when the phase change happens?
- Does speeding one subcircuit speed up the others? We can check by logging the paper's progress
  measures in every run.

**Optional second experiment (placebo clamp).** In the toy model, extend to 4–5 factors and check
whether clamping *any* k factors gives the same smoothing. In the transformer, clamp a component
that is not part of the circuit, such as a non-previous-token L1 head's pattern. The paper predicts
no smoothing; H_alt predicts smoothing if the clamp shortens the chain.

## 5. Compute

Code: https://github.com/aadityasingh/icl-dynamics, written in JAX/Equinox. It includes the
precomputed Omniglot ResNet18 features, plus `ih_paper_runs.sh`, `ih_paper_plots.ipynb` and
`simple_model_solver.py`. The paper reports a full run taking about 7 minutes on a laptop CPU, so we
can reproduce the paper's figures at full scale with no shrinking.

The main grid is roughly 3 data settings × 5 LR conditions × 5 seeds = 75 runs. Adding the
reproduction and clamp runs gives under about 20 A100-hours, well within the 100-hour budget.

**Code we need to add:**

- LR multipliers per parameter group, using `optax.multi_transform` around the existing
  `optax.adam`.
- A script to extract T and the transition width from the run logs.

## 6. Timeline

| Date | Goal |
| --- | --- |
| Oct 30 (check-in) | Revised claim, the weak points and H_alt with its prediction table. The code is cloned and the default run started. |
| Nov 6 | Reproduce Fig. 3a and Fig. 5b on 3–5 seeds. Define T and the width quantitatively. |
| Nov 13 | Implement the LR-group multipliers. Pilot the default setting, checking that boosting B or C moves T at all. Reproduce Fig. 6 on 5 seeds. |
| Nov 20 (report review) | Full draft with preliminary results from the grid. |
| Dec 1–10 | Full grid with 5 seeds; optional placebo clamp; figures. |
| Dec 17 | Final 4-page report, appendix (who did what, AI-use statement) and code link. |

**Suggested split:**
- One person: reproduction and seeds.
- One person: LR-multiplier code and the grid.
- One person: toy model and the T-prediction analysis.
- One person: writing and figures.
