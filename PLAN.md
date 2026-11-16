# Research plan: in what order do the pieces of an induction head form, and why?

This is a working plan for the team, not report text. The course rules say the report's analysis and
conclusions must be our own, and that AI use must be disclosed in the appendix. This plan was drafted
with Claude, so we should disclose that.

**Structure** (as agreed):
- **Part 1, main contribution:** fill the gap between two incompatible accounts of induction-head
  formation.
- **Part 2, supporting contribution:** tie up the loose ends those papers leave (theory, controls,
  statistics).
- **Part 3, simulation plan:** every ablation, organized so each one answers a stated question.
- **Part 4, optional:** what a conference version would add.

Parts 1–3 are the course project. Part 4 is for later.

Sections: 0. Status · 1. Background and the gap · 2. Part 1 · 3. Part 2 · 4. Part 3 · 5. Part 4 ·
6. Metrics · 7. Code · 8. Compute · 9. Timeline and split · 10. Risks · 11. What we dropped and why

---

## 0. Status (Nov 16)

| Done | Where | Result (seed 0) |
|---|---|---|
| ResNet18 features from raw Omniglot | `code/data.ipynb` | Identical to the authors' features |
| From-scratch reproduction of Fig. 3 (PyTorch) | `code/reproduce.ipynb` | Plateau at log 2, phase change at 0.2–0.4M sequences, as in the paper |
| Clamping tutorial | `code/clamping_basics.ipynb` | Toy model, hooks, gradient checks |
| Fig. 6 extended to all 7 clamp conditions | `code/clamping.ipynb` | One free subcircuit: smooth; two free: a plateau; classes slow B, labels slow C; A alone is fastest |

Facts established along the way:
- The paper's x-axis is sequences seen. A full run is 31,250 steps of batch 32.
- A run takes 1–6 minutes on CPU, so compute is not a constraint.
- Everything so far is a single seed.

---

## 1. Background and the gap

### Three accounts of how an induction head forms

**Singh et al. (ICML 2024), from clamping**
- **Setting:** 2-layer transformer on Omniglot, 2-way 1-shot, with frozen ResNet features, Adam,
  cross-entropy, LayerNorm and standard initialization.
- **Claims:**
  - The circuit consists of three subcircuits:
    - **A** (previous-token head);
    - **B** (QK match);
    - **C** (copy).
  - Each learns smoothly when the other two are clamped.
  - The phase change comes from their *multiplicative interaction*, modelled by (abc − a\*b\*c\*)².
- **Implied by the toy model:** the factors grow *together* out of a saddle at zero, where every
  gradient vanishes.

**Musat et al. (2025, [2511.01033](https://arxiv.org/abs/2511.01033)) and Musat, Pimentel, Zucchet,
Hofmann (2026, [2607.11875](https://arxiv.org/abs/2607.11875)), from theory**
- **Setting:** a simplified transformer with a disentangled residual stream and merged QK, MSE loss,
  population gradient descent, zero initialization, and **orthonormal inputs**.
- **Results:**
  - Training stays on a low-dimensional invariant manifold.
  - Three coordinates, α (≈ A), β (≈ B) and γ (≈ C), carry the induction head.
  - They emerge **in sequence: γ (copy) first in Θ(N), then β, then α, each in Θ(N²)**, where N is the
    number of item-label pairs.
- **Why the sequence:** untrained attention is uniform, so its output already contains the correct label
  with weight about 1/N. That gives copy a gradient from the start, unlike the toy model.

**Howe (2026, [2609.19000](https://arxiv.org/abs/2609.19000)), empirical, language-model setting**
- The previous-token head forms **first**, and its formation time predicts each seed's induction-head
  emergence (rank correlation 0.977).

### The gap
These accounts disagree on the **order** in which A, B and C form:

| Account | Order |
|---|---|
| Singh | simultaneous |
| Musat | C → B → A |
| Howe | A first |

The papers don't cite each other: neither Musat paper cites Singh et al. 2024. Each holds under different
assumptions, and nobody has tested which assumption is responsible. Our own clamping results add to the
puzzle: alone, A learns fastest, which fits Howe but not Musat.

Two facts suggest where to look:
1. **Musat's ordering is proven "for large enough N".** Singh's task has N = 2, where the uniform-attention
   head start (~1/N) is large for *every* subcircuit, so the ordering may compress or flip.
2. **Musat assumes orthonormal inputs.** Omniglot ResNet features have a cosine similarity of about 0.8
   between *different* characters. That weakens the signal B needs and changes what A must deliver.

---

## 2. Part 1 (main contribution): the emergence order of the induction circuit, and what controls it

**Question.** In Singh's realistic setting, in what order do A, B and C form? Which of the assumptions
that separate Singh's setting from Musat's decides the order and the shape of the phase change?

**Approach: build a phase diagram between two anchor settings.**

| Axis | Musat anchor | Singh anchor | Levels we sweep |
|---|---|---|---|
| X1 input correlation ρ | 0 (orthonormal) | ≈ 0.8 (ResNet) | synthetic ρ ∈ {0, 0.2, 0.4, 0.6, 0.8}; ResNet features raw and **whitened** |
| X2 context pairs N | large (theory) | 2 | N ∈ {2, 3, 4, 8} (as an offset-size knob, not to re-derive Musat's N² law) |
| X3 initialization | zero / very small | LeCun normal | scale ε ∈ {1, 0.1, 0.01} × LeCun |
| X4 loss | MSE | cross-entropy | {MSE, CE} |
| X5 optimizer | (full-batch) GD | Adam, lr 1e-5 | {SGD with large batch, Adam} |

**Measuring the order.** We build three **causal progress measures**, one per subcircuit. Each scores
one subcircuit at a checkpoint while the other two are *idealized at evaluation time only*, using the
clamp code we already have (no clamping during training):
- **A_iso(t):** accuracy when layer 1's output is read by the ideal cosine matcher and perfect copy (the
  "A only" forward pass).
- **B_iso(t):** accuracy, or the logit gap, of layer 2's QK on perfect previous-token input with perfect
  copy (the "B only" forward pass).
- **C_iso(t):** accuracy when the induction head's attention is set perfect (the "C only" forward pass).
- **Emergence time** T_A, T_B, T_C = the first time each measure reaches 50% of its final gain.
- **Order** = the ranking of the T's.
- **Cross-check** with weight-space measures adapted from Musat's equations 20–22, and with Singh's
  induction strength.

**Predictions to tell the accounts apart:**

| Account | Prediction |
|---|---|
| Singh (simultaneous saddle) | T_A ≈ T_B ≈ T_C ≈ T; all three measures rise together at the phase change |
| Musat (sequential) | T_C < T_B < T_A, with clear separation; holds near the Musat anchor and degrades towards the Singh anchor |
| Howe (A first) | T_A < T_B, T_C, at least in the Singh anchor |

**Deliverables:**
- **(i)** The emergence order and its spread over seeds at the Singh anchor.
- **(ii)** A phase diagram: the order and the phase-change sharpness W/T as functions of ρ and N, plus
  the effect of each remaining axis.
- **(iii)** Which assumption is responsible for any switch.

Any result is informative. If the Musat order holds even at the Singh anchor, the theory extends far
beyond its assumptions and Singh's simultaneous toy model is wrong. If the order changes, we identify
the boundary.

---

## 3. Part 2 (supporting contribution): loose ends in those papers

### 2A. Theory: a three-factor model with offsets
- **The model.** It contains Singh's toy model and Musat's mechanism as limits:
  - margin m = γ · (u_B + β·(u_A + α));
  - the loss is either cross-entropy on m or (m − m\*)²;
  - u_A and u_B are the head starts that untrained attention provides (both ~1/N in Musat's setting).
- **The two limits:**
  - **u_A = u_B = 0 gives Singh's pure product**: a degenerate saddle with simultaneous growth.
  - **Small but nonzero u gives Musat's sequence.** γ has a gradient at once (∝ u_B), then β (∝ γ·u_A),
    then α (∝ γβ).
- **Results to prove (gradient flow):**
  1. The emergence order as a function of (u_A, u_B).
  2. Plateau length and transition width W/T as functions of the u's and the initialization scale ε. The
     pure-product case gives escape time ~ ε^{−1} for three factors and log(1/ε) for two (the Saxe-type
     result; we cite it).
  3. What each clamp does in this model: which clamp conditions are exponential, and which keep a
     plateau.
  4. How the full model's time depends on the isolated clamp timescales.

  This replaces the earlier T ∝ √(τ_A τ_B τ_C) guess, which assumed u = 0.
- **Mapping u to our task.**
  - u_B: the uniform-attention weight on the correct label: 1/5 of the query's attention at N = 2, and
    half of the attention that goes to the two labels.
  - u_A: how much the previous image already leaks into a label token through causal uniform attention
    (also about 1/2 at N = 2), discounted by the feature correlation ρ.

  This makes Part 1's axes N and ρ *predictions of the theory*, not just ablations.
- **Definitions:**
  - **Clamping:** gradient flow on a reduced loss.
  - **Isolated subcircuit:** a clamp is isolating if gradients reach only that subcircuit's parameters.
  - **Phase change:** W/T → 0 as ε → 0.
  - The Adam caveat: the argument via gradient signal-to-noise ratio on the plateau, measured
    empirically.

### 2B. Controls Singh et al. never ran: placebo clamps
Before we use clamps as measuring tools (Part 1), we need to show that they work *because they supply
the right computation*. They could instead work because any intervention, or any shortening of the chain
of learned parts, smooths the loss. Five placebos, each matched to the real clamp in its statistics:

| Placebo | Matches | Wrong because |
|---|---|---|
| Permuted match: query attends one-hot to the *wrong* label | perfect-match clamp | wrong content, same entropy |
| Random one-hot attention | perfect-match clamp | random content |
| Batch-shuffled copy logits | perfect-copy clamp | same distribution, no information |
| Shuffled previous-token input to layer 2 | layer-1 clamp | two-pass structure kept, content wrong |
| Fixed pattern on a non-previous-token layer-1 head | layer-1 clamp | removes a degree of freedom outside the circuit |

- **Singh's interpretation predicts:** placebos neither smooth nor speed learning.
- **Chain-length / intervention-shock alternative predicts:** they do.
- **Toy companion:** in the offset model with 4–5 factors, check whether clamping *any* k factors smooths
  equally.

### 2C. Statistics and robustness of Singh's main figures
- **Seeds:** 5 seeds for Figs. 3, 5b and 6 (the paper uses one seed in its main figures). Report the
  effects (classes → B, labels → C) with confidence intervals.
- **Our new clamp definitions:** the β sensitivity of the ideal-matcher clamps (B clamped, A only).
- **Representation dependence of the data effects:** do "classes slow B" and "labels slow C" survive
  with synthetic features at several ρ? This comes for free from Part 1's grid.

---

## 4. Part 3: simulation plan

**Organizing rule.** Every run belongs to one block, and every block answers one question. Defaults
everywhere: 5 seeds; Singh's model (2 layers, d = 64, 8 heads with one active layer-2 head for anything
involving clamps); 2e6 sequences for normal runs and 3e5 for clamped runs, unless a block says
otherwise.

### Block S0 – Infrastructure validation (prerequisite)
- **S0.1** Re-run Fig. 3 and the 7-condition Fig. 6 with 5 seeds (Singh anchor, ResNet features).
  Output: baseline means and spreads.
- **S0.2** Check that the causal progress measures behave: they should equal 1 for idealized inputs, and
  on a trained model they should match the clamp accuracies.
- **S0.3** Musat anchor sanity check: synthetic orthonormal inputs, small initialization, MSE, SGD.
  Reproduce Musat's order γ → β → α qualitatively, and N-scaling at N ∈ {4, 8}.

### Block S1 – Part 1 core: the anchor-to-anchor factorial
- **Axes:** X1 (ρ = 0 or ResNet), X3 (small or LeCun init), X4 (MSE or CE), X5 (SGD or Adam).
- **Design:** a full 2⁴ = 16-configuration factorial, all at N = 2.
- **Runs per configuration:** normal training with dense checkpoints for the progress measures, plus the
  three single-subcircuit clamps (A only, B only, C only).
- **SGD learning rate:** tuned once per configuration on seed 0 with short runs.
- **Output:** the emergence order and W/T per configuration, and the main effects and interactions of
  each axis.

### Block S2 – Part 1 sweeps along the two key knobs
- **S2.1 Correlation:** ρ ∈ {0, 0.2, 0.4, 0.6, 0.8}, plus raw and whitened ResNet features. Run at both
  anchors' other settings.
- **S2.2 Context pairs:** N ∈ {2, 3, 4, 8}, N-way 1-shot, at both anchors. This needs the clamps and
  progress measures generalized to N pairs.
- **Output:** the phase diagram over (ρ, N): emergence order, the spread between T_A, T_B and T_C, and
  W/T.

### Block S3 – Part 2A: theory simulations (no transformer)
- The offset model on a grid of (u_A, u_B, ε): plateau length, order and W/T against the propositions.
- The 4–5-factor extension, for the placebo companion.
- **Fit check:** estimate u_A and u_B from S1/S2 runs at initialization (uniform-attention baselines),
  plug them into the model, and compare the predicted order and timing with the measured ones.

### Block S4 – Part 2B: placebo clamps
- 5 placebos × 2 anchors × 3 data settings (default, C = 200, L = 15).
- **Compare** with the matching real clamps. Measure smoothness (W/T and log-scale shape) and speed
  (time to half the starting loss).

### Block S5 – Part 2C: data dependence across representations
- C ∈ {50, 100, 200} and L ∈ {5, 10, 15} for the three single-subcircuit clamps and normal training.
- Feature types: ResNet, whitened ResNet, and synthetic with ρ ∈ {0, 0.8}.
- **Output:** whether "classes slow B, labels slow C" depends on the representation.

### Block S6 – Mechanism diagnostics (cheap, logged in every run)
- Gradient signal-to-noise ratio per subcircuit parameter group (for the Adam caveat in 2A).
- Attention entropy of the active heads at the query.
- Singh's induction strength.

These are logged, not run as separate experiments, so they cost no extra runs.

### Coverage table

| Question | Block |
|---|---|
| Which order holds in Singh's setting? | S0.1, S1 |
| Which assumption controls the order? | S1 (main effects), S2 |
| Does Musat's theory reproduce in our code? | S0.3 |
| Does the offset theory predict order and timing? | S3, fit to S1/S2 |
| Are clamps valid measurement tools? | S4 |
| Are Singh's data effects robust (seeds, representation)? | S0.1, S5 |
| Is the GD theory applicable under Adam? | S6 (gradient SNR), S1 (X5 axis) |
| Role of attention sharpness | S6 (entropy), S1 |

---

## 5. Part 4 (optional): towards a publication
- **Theory:** full proofs for 2A, including random initialization (following Musat 2026's
  invariant-manifold treatment) and the cross-entropy case.
- **Scale:** more active heads, depth 3, a small language model on natural text with a previous-token
  head. Test whether our order predictor reproduces Howe's "A first" result and his forecasting
  correlation.
- **Bridge to Musat 2026's circuit detection:** project our trained weights onto their manifold
  coordinates, and compare the result with the clamp-defined subcircuits.
- **A quantitative law:** across all configurations, predict the phase-change time from u_A, u_B and the
  isolated timescales. Report where it breaks.
- **A second encoder** (DINOv2) and a second task family (Musat 2026's block-list tasks).
- **Release:** a clean PyTorch package for clamping and causal progress measures.

---

## 6. Metrics (shared by all blocks)

| Metric | Definition |
|---|---|
| T | first eval point where the training loss < (log 2)/2 |
| W | sequences between the loss crossing 0.9·log 2 and 0.1·log 2 |
| W/T | sharpness: small means a phase change |
| T_A, T_B, T_C | first time each causal progress measure reaches 50% of its final gain |
| Order | ranking of T_A, T_B, T_C; also report the gaps (T_A − T_B, etc.) normalized by T |
| τ (clamped runs) | time to half the starting loss; an exponential-fit τ as secondary only, because R² proved unreliable (`clamping.ipynb`) |
| Gradient SNR | ‖mean gradient‖ / s.d. across microbatches, per subcircuit group |
| Attention entropy | entropy of active heads' query rows |

**Reporting:** mean ± s.d. over 5 seeds, with every prediction marked as confirmed or refuted.

---

## 7. Code

**Have** (PyTorch):
- the data pipeline;
- Singh's model;
- the 7 clamp conditions;
- the gradient-check table;
- cached logging.

**To build, in order:**
1. A `code/icl/` package (data, model, clamps, train, metrics) and a config-driven run script with one
   process per run.
2. **Feature sources:** ResNet, whitened ResNet, and synthetic Gaussian classes with controlled ρ.
3. **Training options:** MSE loss, an initialization-scale factor, SGD, and dense checkpointing.
4. **Causal progress measures** (A_iso, B_iso, C_iso), computed from checkpoints.
5. **N-pair sequences**, with the clamps and progress measures generalized to N pairs.
6. **Placebo clamps.**
7. **The offset toy model** (pure PyTorch, a few lines).
8. **Analysis:** metrics, the phase-diagram plots and the theory fit.

---

## 8. Compute

Measured on CPU: a normal run of 2e6 sequences takes about 6 minutes and a clamped run about 1 minute.
Longer contexts cost proportionally more.

| Block | Runs (approx.) | CPU-hours (approx.) |
|---|---|---|
| S0 baseline + checks | 40 normal + 150 clamped | 7 |
| S1 factorial (16 configs × 5 seeds × [1 normal + 3 clamps]) | 80 + 240 | 12 |
| S2 sweeps (≈ 16 settings × 2 anchors × 5 seeds × [1 + 3]) | 160 + 480 | 30 |
| S3 toy model | — | < 1 |
| S4 placebos (5 × 2 × 3 × 5) | 150 clamped | 3 |
| S5 data dependence (4 features × 5 settings × 4 conditions × 5 seeds) | 100 + 300 | 15 |
| **Total** | **~1,700** | **~70** |

This is a few days on one multi-core machine. The A100 is optional.

---

## 9. Timeline and split (course deadline Dec 17)

| Date | Goal |
|---|---|
| Nov 20 (report review) | Draft with the reproduction (Figs. 3, 6 with 7 conditions), the gap (Section 1) and the Part 1 design |
| Nov 27 | Package, feature sources, progress measures; S0 done |
| Dec 4 | S1 factorial and S4 placebos done; offset-model propositions drafted, S3 simulations |
| Dec 11 | S2 sweeps (at least ρ), S5; theory fit |
| Dec 17 | Final 4-page report + appendix (who did what, AI-use statement, code link) |
| Jan+ | Part 4, if we go for a submission |

**Suggested split:**
- **Infrastructure and Part 1:** package, feature sources, progress measures, S0, S1.
- **Sweeps and data:** N-pair generalization, S2, S5.
- **Theory:** 2A propositions, S3, the theory fit.
- **Controls and writing:** S4 placebos, statistics, figures, report.

---

## 10. Risks
- **The progress measures disagree with each other**, causal vs weight-space. Mitigation: report both,
  and treat agreement as a robustness criterion.
- **No clean order anywhere** (everything near-simultaneous at N = 2). That would itself support Singh's
  picture for short contexts. The N sweep then shows where Musat's order appears.
- **SGD runs need tuning**, and some configurations may not train. Use short pilot runs, and drop
  configurations that fail with the reason recorded.
- **Our ideal-matcher clamp is our own definition.** Its β sensitivity is reported, and the progress
  measures use it only at evaluation time.
- **Overlap.** Musat 2026 or a successor could cover realistic inputs. Mitigation: move fast on S1; the
  clamping link and the Omniglot setting remain ours.

---

## 11. What we dropped and why

| Earlier idea | Decision | Reason |
|---|---|---|
| Emergence-time scaling with context length (old H6) | dropped as a goal; N kept only as an offset knob | Musat (Θ(N²) proof), Aoyama et al. ICML 2026 ([2511.16893](https://arxiv.org/abs/2511.16893)), Baherwani et al. 2026 ([2606.25010](https://arxiv.org/abs/2606.25010)) |
| Optimizer power laws and weight-decay sweep (old H1) | reduced to the Adam/SGD axis X5 | Zucchet et al. NeurIPS 2025 ([2505.17863](https://arxiv.org/abs/2505.17863)) already show optimizer-dependent power-law emergence times |
| CKA / subspace coupling (old H2) | replaced by weight-space progress measures and Musat-coordinate projection (Part 4) | Musat 2026's invariant-manifold coordinates are the principled version |
| Attention-entropy clamps (old H5) | reduced to entropy logging (S6) | Sparse-attention emergence is covered by Zucchet et al. 2025 and Lavie et al. 2026 ([2606.12058](https://arxiv.org/abs/2606.12058)) |
| DINOv2 encoder (old H3) | moved to Part 4; synthetic ρ and whitened ResNet are in Part 1 | The controlled ρ sweep tests the same hypothesis more cleanly |
| Per-subcircuit learning-rate boosts (old E7) | dropped | Clamps plus causal progress measures answer the bottleneck question more directly |
| T ∝ √(τ_A τ_B τ_C) prediction | replaced by the offset model (2A) | It assumed a pure product; Musat's head-start mechanism shows offsets matter |
| Batch size, task diversity, transience, in-context vs in-weights competition | out of scope | Aoyama et al. 2026; Kim et al. 2024; Singh et al. 2023, 2025; Musat 2026 |

**Related work to cite:**
- Olsson et al. 2022; Reddy 2024 ([2312.03002](https://arxiv.org/abs/2312.03002)); Singh et al. 2024.
- Musat et al. 2025; Musat et al. 2026; Howe 2026.
- Zucchet et al. 2025; Baherwani et al. 2026; Aoyama et al. 2026.
- Edelman et al. 2024 ([2402.11004](https://arxiv.org/abs/2402.11004)); Chen et al. 2024
  ([2409.10559](https://arxiv.org/abs/2409.10559)); Wang et al. 2024
  ([2410.11474](https://arxiv.org/abs/2410.11474)).
- Lavie et al. 2026; Kim et al. 2024 ([2410.05448](https://arxiv.org/abs/2410.05448)).
- Singh et al. 2023 ([2311.08360](https://arxiv.org/abs/2311.08360)) and 2025
  ([2503.05631](https://arxiv.org/abs/2503.05631)).
- Minegishi et al. 2025 ([2505.16694](https://arxiv.org/abs/2505.16694)); Sahin et al. 2025
  ([2511.05743](https://arxiv.org/abs/2511.05743)).
- Saxe et al. 2014 (deep linear dynamics).
