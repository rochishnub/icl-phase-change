# Research plan: what controls the induction-head phase change?

Base paper: Singh et al. (ICML 2024), "What needs to go right for an induction head?"

This is a working plan for the team, not report text. The course rules say the report's analysis and
conclusions must be our own, and that AI use must be disclosed in the appendix. This plan was drafted
with Claude, so we should disclose that.

**Contents**
0. Status
1. The paper's claim, stated precisely
2. Mathematical framework (extension of the paper)
3. Alternative hypotheses
4. Experiments
5. Shared definitions and metrics
6. Code
7. Compute
8. Priorities, timeline and split
9. Risks

---

## 0. Status (Nov 16)

| Done | Where | Result |
|---|---|---|
| ResNet18 features from raw Omniglot | `code/data.ipynb` | Identical to the authors' features |
| From-scratch reproduction of Fig. 3 (PyTorch) | `code/reproduce.ipynb` | Plateau at log 2 until ~0.18M sequences, phase change at 0.2–0.4M, as in the paper |
| Clamping tutorial | `code/clamping_basics.ipynb` | Toy model, hooks, gradient checks |
| Fig. 6 extended to all 7 clamp conditions, 5 data settings | `code/clamping.ipynb` | Single-subcircuit curves are smooth; every two-subcircuit condition shows a plateau; more classes slow only B, more labels slow only C; A alone is fastest and hardly data-dependent |

Facts we established along the way:
- The paper's x-axis "# sequences seen" really is sequences: the authors' loop steps by the batch size,
  so a "1e6-iteration" run is 31,250 steps of batch 32.
- A full default run takes about 3 minutes on a 4-core CPU; a clamped Fig. 6 run takes about 1 minute.
  Compute is not a constraint (Section 7).
- All results so far are **one seed**. Everything in Section 4 uses at least 5 seeds.

---

## 1. The paper's claim, stated precisely

**Setting.** A 2-layer attention-only transformer learns a 2-way, 1-shot task on Omniglot. Labels are
re-drawn for each sequence, so the task can only be solved in context.

**Claim (P).**
- **P1 – decomposition.** The induction circuit consists of three subcircuits:
  - **A:** the previous-token head (layer-1 attend and copy);
  - **B:** the QK match (layer-2 W_Q, W_K);
  - **C:** the copy (layer-2 W_V, W_O and the unembedding).
- **P2 – smooth parts.** Each subcircuit, learned alone with the other two clamped, learns smoothly
  (exponentially).
- **P3 – interaction causes the phase change.** The plateau and phase change come from the
  *multiplicative interaction* of A, B and C. The intuition is the toy model (abc − a\*b\*c\*)².
- **P4 – data dependence.** Data properties shift the phase change by slowing a specific subcircuit:
  more classes slow B, more labels slow C.

**What the paper does not show:**
- No quantitative definition of "phase change" vs "smooth".
- No proof that the transformer's loss has the toy model's product form.
- No prediction of the full model's phase-change time from the subcircuit timescales.
- Clamps are never compared against placebo clamps.
- Only one optimizer (Adam, lr 1e-5, no weight decay), one feature encoder, one context length.
- One initialization seed in the main figures.

Our project does two things, and both are publishable:
- **(i) Complete the paper's theory** (Section 2).
- **(ii) Test whether P3 and P4 survive controls**, using six alternative hypotheses (Section 3).

---

## 2. Mathematical framework (extension of the paper)

The paper's only theory is Appendix F: it proves that 0 is a saddle point of the toy loss, and that the
Hessian there is zero. We extend it in four steps. The mathematics in 2.2 is known from deep linear
networks (Saxe et al. 2014; Arora et al. 2018; saddle-to-saddle dynamics), so we cite it. What is new is
the connection to clamping and to induction heads.

### 2.1 Definitions
- **Clamping.** Write the network as f(x; θ) = g(h(x; θ_h), x; θ_g). Clamping h to h\* means
  running gradient flow on the reduced loss L̃(θ_g) = E[ℓ(g(h\*(x), x; θ_g))].
- **Isolated subcircuit.** A clamp *isolates* subcircuit S if L̃ depends on S's parameters (and
  embeddings) only. The gradient table in `clamping.ipynb` checks this condition.
- **Phase change.** Take a family of loss curves indexed by the initialization scale ε. It has a phase
  change if the escape time T(ε) → ∞ while the transition width W(ε) stays bounded, so W/T → 0. A
  curve is *smooth* if W/T stays bounded away from 0, as for an exponential. Section 5 gives the
  finite-sample versions of T and W.

### 2.2 Theorem: plateau length in the N-factor model
- **Model.** N vectors x₁…x_N with learning rates η₁…η_N and loss ½‖⊗xᵢ − ⊗xᵢ\*‖².
- **Reduction.** On the balanced manifold xᵢ²/ηᵢ = const (conserved by gradient flow), the dynamics
  reduce to one scalar ODE: u′ = P·u^{N−1}(s − P·u^N), where P = √(∏ηᵢ).

| Free factors | Loss curve | Escape time from scale ε |
|---|---|---|
| 1 | exponential | ~ 1/η |
| 2 | sigmoid-shaped | ~ log(1/ε) / (sP) |
| N ≥ 3 | plateau, then abrupt drop | ~ ε^{−(N−2)} / ((N−2)·s·P) |

**Corollaries:**
- **(a)** Clamping k of N factors leaves N − k free. The curve is exponential exactly when one factor is
  free, which formalizes P2 and Fig. 5a.
- **(b) The T-prediction.** For N = 3, each factor learned alone has τᵢ ∝ 1/ηᵢ, so
  **T ∝ √(τ_A·τ_B·τ_C)**. The full model's phase-change time follows from the isolated timescales.
- **(c) Coupling.** The conservation law says the factors grow *together*. This matters for H2.

**Still to do:**
- Write the proof (scalar ODE plus the conservation law).
- Handle random (not small) initialization in dimension d, where the starting overlap is about 1/√d,
  so the effective ε is about d^{−1/2}. The paper's toy model uses N(0,1) initialization, so this case
  is needed.
- Add simulations that confirm the scaling exponents.

### 2.3 Proposition: the transformer's loss reduces to a product near the plateau
- **Reduced model.** One scalar per subcircuit:
  - α: the previous-token attention gap (A);
  - β: the QK match scale (B);
  - γ: the copy gain (C).
- **Margin.** For a 2-way, 1-shot sequence, the margin between the correct and incorrect label is
  m ≈ γ·tanh(αβΔ/2). Here Δ is how much more the query's features resemble the matching image than the
  distractor. Near the plateau, m ≈ γαβΔ/2: a product of three factors.
- **What follows:**
  1. **Two stages.** Falling from log L to log 2 needs only the direct label → logit path, a single
     factor, so it is fast and exponential. Falling below log 2 needs all three factors, so Theorem 2.2
     with N = 3 applies.
  2. **Each Fig. 5b clamp fixes one of α, β, γ.**
  3. **Several heads add their margins**, m = Σₕ γₕαₕβₕ. This explains the redundant heads in
     Section 3.1 of the paper.
  4. **The data properties enter through two terms:** Δ, which depends on the features and on C, and
     the label term, which depends on L.
- **Assumptions to state:** idealized subspaces with no superposition, linearization near the plateau,
  and one head per subcircuit.
- **First, a literature check:** Musat et al. (arXiv 2511.01033) derive induction-head emergence times
  and may already cover part of this.

### 2.4 Adam vs gradient descent
The theory is for gradient flow, but training uses Adam. Pure sign descent would not give power-law
plateaus. The argument we need: on the plateau the mean gradient is much smaller than the minibatch
noise, so Adam's denominator is roughly the constant noise level, and Adam behaves like rescaled SGD.

- **Test:** log the per-step gradient signal-to-noise ratio during the plateau.
- **Ties to H1:** Experiment E1 compares Adam and SGD directly.

### 2.5 How the framework connects to each hypothesis

| Hypothesis | Handle in the framework |
|---|---|
| H1 optimization geometry | 2.4: the GD vs Adam assumption; weight decay adds a term that shrinks ε |
| H2 latent coupling | Corollary (c): the theory itself predicts coupled growth; the test is whether the coupling is stronger than that |
| H3 representation artifact | Δ in 2.3: the feature-similarity gap sets the speed of B |
| H4 intervention shock | 2.1: a clamp should help only if it isolates a factor; a placebo clamp should not |
| H5 attention entropy | β in 2.3 acts as an inverse temperature; the plateau may be a high-entropy trap |
| H6 context saturation | 2.3 with N context pairs: the margin and Δ both change with N |
| H0 chain length (earlier alternative) | Theorem 2.2: the plateau depends on the *number* of free factors, not on which ones they are |

---

## 3. Alternative hypotheses

Each hypothesis states what it challenges in P, a prediction that differs from P, and the test. **H0**
is our earlier main alternative. **H1–H6** are the new directions.

### H0 – Chain length (generic saddle)
- **Challenges:** P1, P3, i.e. that the *specific* A/B/C decomposition matters.
- **Claim:** the plateau comes from composing several learned maps that all start small. Any clamp that
  shortens that chain smooths the curve, whether or not it removes a meaningful subcircuit.
- **P predicts:** only clamps on circuit components smooth the loss; boosting the slow subcircuit
  removes the data-induced delay, an interaction specific to the subcircuit.
- **H0 predicts:** smoothing grows with the number of factors removed; boosting any factor helps about
  equally.
- **Tests:** E4 (placebo clamps) and E7 (learning-rate boosts per subcircuit).

### H1 – Optimization geometry
- **Challenges:** "circuit independence causes the phase drop", i.e. that the phase change is a property
  of the circuit rather than of the optimizer.
- **Claim:** the plateau and drop depend on the optimizer's geometry: Adam's per-coordinate
  normalization, its implicit sign-like updates, and the absence of weight decay. Under SGD, or with
  weight decay, the shape or the ordering may change.
- **P predicts:** the phase change exists under any reasonable optimizer. Clamped subcircuits stay
  smooth, and the data ordering (classes slow B, labels slow C) stays the same.
- **H1 predicts:** under SGD, the plateau length scales differently (Theorem 2.2 applies exactly), or
  the clamped curves stop being exponential. Weight decay can delay the escape or remove the phase change
  entirely, because it pulls factors back towards 0.
- **Test:** E1.

### H2 – Latent manifold coupling
- **Challenges:** independent evolutionary trajectories, i.e. that A, B and C form as separable pieces.
- **Claim:** the subcircuits' representations are coupled from the start and rotate together in shared
  subspaces. The decomposition is a convenient description, not a causal separation.
- **P predicts:** A's subspace (layer-1 output) stabilizes before or during the drop, B's and C's
  subspaces lock in at the drop, and the subspace angles change in order.
- **H2 predicts:** all subspaces rotate simultaneously, with the strong coupling present well before the
  drop. Corollary (c) predicts *some* coupling, so the test is whether the coupling exceeds what the
  balanced dynamics give.
- **Test:** E2.

### H3 – Representation artifact
- **Challenges:** whether the bottlenecks are universal (classes slow B, labels slow C).
- **Claim:** the P4 orderings are a property of the frozen ResNet18 features (their class-similarity
  structure), not of induction-head formation.
- **P predicts:** with other encoders, or with synthetic embeddings, more classes still slow B and more
  labels still slow C.
- **H3 predicts:** the B-vs-classes effect changes size or sign with the encoder, tracking the feature
  similarity gap Δ (Section 2.3).
- **Test:** E3.

### H4 – Intervention shock
- **Challenges:** that the clamped values are *semantically necessary*, i.e. that smoothing happens
  because the clamp supplies the correct computation.
- **Claim:** smoothing comes from the intervention itself: fixed activations, a removed degree of
  freedom, or a changed loss scale. It does not come from supplying a correct subcircuit.
- **P predicts:** placebo clamps (wrong but matched in statistics) do *not* smooth the loss and do not
  speed learning.
- **H4 predicts:** placebo clamps smooth the loss about as much as the correct clamps.
- **Test:** E4 (this absorbs our earlier "placebo clamp" idea).

### H5 – Attention entropy
- **Challenges:** multi-component cooperative alignment as the cause of the plateau.
- **Claim:** the plateau is an entropy trap. Attention starts near-uniform, the gradient through a
  high-entropy softmax is small, and the drop happens when the entropy collapses. That is a property of
  the softmax temperature, not of three components aligning.
- **P predicts:** clamping the temperature or entropy does not remove the plateau unless the
  subcircuits are also formed. The entropy falls *as a consequence* of B forming.
- **H5 predicts:** lowering the attention temperature (scaling the logits up) shortens the plateau
  roughly as much as clamping B, and the entropy drop precedes the loss drop.
- **Test:** E5.

### H6 – Context saturation
- **Challenges:** that the subcircuits have intrinsic formation timelines.
- **Claim:** the timelines depend on context length. With more exemplar-label pairs in context, the
  match problem gets harder and the copy target more diluted. The "bottleneck" assignments of P4 can
  then change with N.
- **P predicts:** the timescales τ_B and τ_C may shift with N, but the decomposition stays valid
  (clamped curves smooth), and Theorem 2.2's T-prediction keeps working with N-dependent τ's.
- **H6 predicts:** the bottleneck changes identity with N, or the clamped curves stop being smooth at
  larger N. Musat et al. report that emergence time grows quadratically in context length; we should
  test whether that comes from B, from C, or from neither.
- **Test:** E6.

---

## 4. Experiments

Default for every experiment unless stated:
- 5 initialization seeds and 1 data split; varying the split seed is an extra check for key results;
- metrics T, W, τ, R² and the plateau loss (Section 5);
- one active layer-2 head for anything involving clamps, as in the authors' Fig. 6.

### E0 – Baseline with seeds (prerequisite for everything)
- Repeat the Fig. 3 and Fig. 6 grid over 5 seeds.
- **Output:** mean ± s.d. of T, τ_B, τ_C and τ_{BC}, so that every later effect is compared against
  seed-to-seed variation.
- **Includes the A-only run** (B and C clamped), now implemented in `clamping.ipynb` with an ideal
  cosine matcher plus perfect copy. It gives τ_A for the T-prediction. Its matcher temperature β is our
  choice: report the β sensitivity alongside it.

### E-Theory – The T-prediction test (core result)
- **Data:** the E0 grid, plus extra data settings (C ∈ {50, 100, 200, 400}, L ∈ {5, 10, 15, 20}).
- **Test:** fit log T = a + b·(log τ_A + log τ_B + log τ_C) across settings.
- **Theorem 2.2 predicts** b = ½.
- **First pass (seed 0, rough):** works for classes, underpredicts for labels (1.11 predicted vs 2.65
  measured at L = 15).
- **If labels keep failing,** test whether the two-stage correction from 2.3 explains the gap. The
  correction is that the starting loss log L, and the time to reach log 2, grow with L.

### E1 – Optimization geometry (H1)
- **Grid:**
  - optimizers: Adam, AdamW with weight decay ∈ {0, 1e-4, 1e-3, 1e-2}, SGD and SGD with momentum
    (tuned learning rate);
  - conditions: normal and the three clamps;
  - data: default and two settings, (C = 200, L = 5) and (C = 50, L = 15).
- **Measure:** whether the plateau survives, its length, whether the clamped curves stay exponential,
  and whether the P4 orderings hold.
- **Also log** the gradient signal-to-noise ratio on the plateau (Section 2.4).
- **SGD runs are also the cleanest test of Theorem 2.2:** vary the initialization scale ε and check
  T ∝ ε^{−1}.

### E2 – Latent manifold coupling (H2)
- Save checkpoints densely around the drop, every 5000 sequences.
- **Track:**
  - linear CKA between layer outputs across checkpoints;
  - principal angles between each subcircuit's subspace and its final subspace. The subspaces are the
    layer-1 OV output, the layer-2 W_Q/W_K row spaces, and the layer-2 W_V/W_O column space;
  - the order and timing of the subspace changes relative to T.
- **Compare against the balanced-dynamics baseline** from Corollary (c): the coupling the theory
  predicts on its own.
- **Cost:** analysis-only, reusing E0 runs with checkpoints.

### E3 – Representation artifact (H3)
- **Encoders:**
  1. ResNet18 (current);
  2. a self-supervised encoder such as DINOv2 ViT-S/14, run on the A100. The weights are a public
     download; they can't be fetched in this sandbox, but they can on the team's machine;
  3. **synthetic embeddings** with a controlled class-similarity structure: random Gaussian class means
     plus within-class noise, with a tunable gap Δ.
- **Measure:** the B-vs-classes and C-vs-labels effects for each encoder.
- **The synthetic family is the key test:** it lets us vary Δ directly and check whether τ_B tracks Δ
  as 2.3 predicts.

### E4 – Intervention shock (H4 and H0)
All clamps are matched in statistics (norms, entropy) to the real ones.

| Placebo | What it changes |
|---|---|
| **Permuted match:** query attention = one-hot on the *wrong* label token | Same entropy and shape as the perfect match, wrong content |
| **Random one-hot:** attend to a random token | Same entropy, random content |
| **Noise-matched copy:** logits = the real copy-clamp logits shuffled across the batch | Same distribution, no information |
| **Off-circuit pattern clamp:** fix the pattern of a layer-1 head that is *not* a previous-token head | Removes a degree of freedom outside the circuit (H0 test) |
| **Shuffled previous-token input:** feed layer 2 a random permutation instead of `A A 0 B A` | Two-pass structure kept, content wrong |

- **P predicts** placebos don't smooth or speed learning. **H4/H0 predict** they do.
- **Toy-model companion:** with 4–5 factors, check whether clamping *any* k factors gives the same
  smoothing. Theorem 2.2 says yes in the toy model, so the transformer test is what tells us whether the
  circuit is special.

### E5 – Attention entropy (H5)
- **Track:** the attention entropy of each head at the query, over training, against the loss.
- **Interventions:**
  - **(a)** a fixed temperature τ_att ∈ {0.25, 0.5, 1, 2} on layer-2 logits, applied throughout
    training (the authors have `opto_set_head_temperature` for this);
  - **(b)** a clamp on the entropy only: rescale the logits each step to a target entropy while keeping
    their ranking.
- **Compare** the plateau shortening from (a) and (b) with that from the perfect-match clamp.
- **Lead–lag check:** does the entropy drop precede the loss drop (H5), or follow the formation of B
  (P)?

### E6 – Context saturation (H6)
- **Vary** the number of exemplar-label pairs N ∈ {2, 3, 4, 6, 8}, keeping it N-way 1-shot.
- **Generalize the clamps beyond 2 pairs:**
  - the perfect match puts 1 on the correct label token;
  - the perfect copy uses the scores to all N label tokens as logits;
  - the previous-token input shifts every position.
- **Measure:** T, τ_B, τ_C and τ_{BC} against N; the clamped smoothness (R²) against N; and the scaling
  exponent of T in N, compared with Musat et al.

### E7 – Learning-rate boosts per subcircuit (H0 vs P; our original main experiment)
- **Groups:**
  - A: layer-1 QK and OV;
  - B: layer-2 W_Q, W_K;
  - C: layer-2 W_V, W_O and the unembedding.
- **Design:** a 3×3 grid of data settings (default; L = 15; C = 200) crossed with boosts (none; B×k;
  C×k), with k ∈ {2, 4}. Implemented with Adam parameter groups.

| | P predicts | H0 predicts |
|---|---|---|
| Boost C under L = 15 | removes most of the label-induced delay | same speed-up as in the default setting |
| Boost B under C = 200 | removes most of the class-induced delay | same as above |
| Cross terms (B under L = 15, C under C = 200) | little rescue: a crossover interaction | rescue comparable to the matched boost |

- **Bonus:** Theorem 2.2 predicts the size of each speed-up, because a boost of k multiplies ηᵢ by k,
  and T ∝ 1/√(∏ηᵢ). So boosting one factor by k should speed up T by about √k.

---

## 5. Shared definitions and metrics

| Metric | Definition |
|---|---|
| **T** (phase-change time) | first eval point where the training loss < (log 2)/2 |
| **W** (transition width) | sequences between the loss crossing 0.9·log 2 and 0.1·log 2 |
| **W/T** | sharpness; a phase change has W/T → small (Section 2.1) |
| **τ** (clamped timescale) | fitted from loss(t) = c + (loss(0) − c)·e^{−t/τ} |
| **R²** of that fit | smoothness: an exponential gives R² ≈ 1 |
| **plateau loss** | median loss in the window before T where the slope is ~0; should be log 2 |
| **attention entropy** | entropy of each layer-2 head's query row, on the fixed eval set |
| **gradient SNR** | ‖mean gradient‖ / s.d. across microbatches, per parameter group |

**Reporting:**
- mean ± s.d. over 5 seeds;
- effects compared against seed variation;
- each pre-registered prediction marked as confirmed or refuted.

---

## 6. Code

Already in the repo (PyTorch):
- `code/reproduce.ipynb` – data, model, training;
- `code/clamping.ipynb` – the A/B/C clamps;
- `code/clamping_basics.ipynb` – the clamping tutorial.

**To do:**
1. **Move the shared code into a small package** `code/icl/` (data, model, clamps, train, metrics), so
   experiments are scripts rather than copies of notebook cells. Keep the notebooks as readable
   walkthroughs that import it.
2. **Add a run script** that takes a config (data, optimizer, clamp, seed) and writes a log file. Use it
   for grids in parallel processes; one CPU thread per run is fastest for this model size.
3. **New features**, by experiment:
   - optimizers, weight decay and per-group learning rates (E1, E7);
   - dense checkpointing and the CKA / subspace-angle code (E2);
   - pluggable encoders and synthetic embeddings (E3);
   - placebo clamps (E4);
   - temperature and entropy clamps, and entropy logging (E5);
   - N-pair sequences with general clamps (E6);
   - the A-only clamp and gradient-SNR logging (E0, 2.4).
4. **Metrics script** that computes Section 5 from the logs, plus the T-prediction fit.

---

## 7. Compute

The model has 66k parameters. Measured on CPU: about 5 ms per step, so about 3 minutes per 1e6-sequence
run, about 6 minutes per 2e6-sequence run, and about 1 minute per clamped 3e5-sequence run. A GPU won't
speed up a single run much; parallel runs are what help.

| Experiment | Runs (approx.) | CPU-hours (approx.) |
|---|---|---|
| E0 baseline grid × 5 seeds (incl. A-only clamp) | 125 | 4 |
| E-Theory extra data settings × 5 seeds | 80 | 3 |
| E1 optimizers × clamps × 3 data × 5 seeds | 360 | 12 |
| E2 (re-uses E0 with checkpoints) | 25 | 1 + analysis |
| E3 encoders (3) × 5 data × 4 conditions × 5 seeds | 300 | 10, plus one-off feature extraction |
| E4 placebos (5) × 3 data × 5 seeds | 75 | 2 |
| E5 temperatures/entropy (6) × 3 data × 5 seeds | 90 | 3 |
| E6 context lengths (5) × 4 conditions × 5 seeds | 100 | 6 (longer sequences) |
| E7 boosts (5) × 3 data × 5 seeds | 75 | 4 |
| **Total** | **~1,200** | **~45 CPU-hours** |

All of this is feasible on one multi-core machine in a few days. The A100 budget (100 h) is only needed
for the DINOv2 feature extraction and for larger extensions.

---

## 8. Priorities, timeline and split

**Tier 1: the publishable core.** The theory plus its quantitative test, and the most direct challenge to
the paper's causal claim.
- Section 2 (definitions, Theorem 2.2, Proposition 2.3)
- E0, E-Theory
- E4 (placebos; this also tests H0)
- E3 with synthetic embeddings

**Tier 2: strong supporting evidence.** E1 (optimizer), E5 (entropy), E7 (learning-rate boosts).

**Tier 3: if time allows.** E6 (context length; new clamp code), E2 (analysis-heavy), E3 with DINOv2.

| Date | Goal |
|---|---|
| Nov 20 (report review) | Draft with the reproduction (Figs. 3, 6), the definitions from 2.1 and the statement of Theorem 2.2; E0 running |
| Nov 27 | `code/icl/` package and run script; E0 done (5 seeds); A-only clamp; E4 placebos implemented |
| Dec 4 | E-Theory fit; E4 and E3-synthetic results; proof of Theorem 2.2 written |
| Dec 11 | Tier-2 experiments; Proposition 2.3 written up |
| Dec 17 | Course report (4 pages + appendix: who did what, AI-use statement, code link) |
| Jan | Tier-3 experiments, write-up for a conference submission (confirm the ICML 2027 deadline) |

**Suggested split:**
- **Theory:** Section 2 (proofs, toy simulations, E-Theory fit).
- **Infrastructure and baselines:** the package, run script, E0, E1, E7.
- **Interventions:** E4 placebos, E5 entropy, E6 context length.
- **Representations and writing:** E3 encoders, E2 analysis, figures and report.

---

## 9. Risks

- **The T-prediction fails for labels**, as the first pass suggests. Mitigation: the two-stage correction
  in 2.3. If it still fails, that is itself a result: "where the three-factor picture breaks".
- **Novelty overlap.**
  - Musat et al. (2511.01033) on emergence time vs context length.
  - Aoyama & Wilcox (2511.16893) on a scaling law in batch size and context length.
  - The deep-linear-network literature for Theorem 2.2.

  We cite these and position our contribution as the link between clamping, subcircuit timescales and
  the full phase change.
- **Effects inside seed noise.** The class → B effect is small (22k → 28k sequences on seed 0). E0 tells
  us early whether it survives.
- **The Adam assumption.** If the gradient SNR on the plateau is not small, Theorem 2.2 applies only to
  SGD runs. In that case E1's SGD arm becomes the main theory test.
- **Clamp design choices.** For each placebo, define and implement both the clamp and its statistical
  match before looking at the results, to avoid tuning to the outcome.
