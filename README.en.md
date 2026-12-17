# moe-load-metrics

**Chinese original → [README.md](README.md)** &nbsp;·&nbsp; English (this page)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24404734.svg)](https://doi.org/10.5281/zenodo.24404734)

> **Cite**: concept DOI `10.5281/zenodo.24404734` (always resolves to the latest version);
> for the DOI of a specific reproducibility snapshot, take the version DOI from the
> [Zenodo record](https://doi.org/10.5281/zenodo.24404734)
> (v0.2.0 = `10.5281/zenodo.24404735`; v0.3.0 = `10.5281/zenodo.24758692`; **v0.3.1 = `10.5281/zenodo.24759664`**).

> **v0.3.0 — main changes (this release):**
>
> 1. **New main result**: additive constant bias (the `correction_bias` form used by aux-loss-free balancing) **cannot restore expert diversity** once routing has collapsed — it can only change *which pair* is selected. Includes a one-line algebraic proof and four independent measurements (see §0).
> 2. **New secondary result**: `cv` is almost unrelated to the number of active experts per layer (global vs per-layer sign agreement 55.7%).
> 3. **Re-defined "plateau"**: not training convergence, but a structure locked into collapse in the no-intervention baseline (see the note in §3a).
> 4. `PITFALLS` grows to **27 entries** (new #26, #27); `data/` gains this release's evidence cards and four probe scripts.
> 5. Fixed stale L1 values in `PITFALLS` and `REPRODUCE` (0.10 → 0.25, 0.06 → 0.11).

> **v0.2.1 (2026-11-21) — main changes:**
>
> 1. **Tool fix**: `check_pair.py` used to compute `L1` on the stored order for `sber` cards
>    (without undoing `reorder_perm`), reporting 0.2493 as **0.1025** — the number already
>    retracted in v0.1.5 — while still printing `PASS`. It now restores the permutation.
> 2. **Reproduction**: `REPRODUCE` gains a section on undoing `reorder_perm` before comparing
>    `L1`, plus how to reproduce the plateau / cross-seed / cumulative-formula results.
> 3. `PITFALLS` grows to **25 entries** (new #25: verifying artifacts is not verifying tools).
> 4. The DOI badge now uses the **concept DOI** (always the latest version).

> **v0.2.0 (2026-11-21) — main changes:**
>
> 1. **Withdrawn**: the Baidu dose scan (2026-11-18) has **no archived logs**, so the injection vector and statistical
>    scope used at the time cannot be verified. **This document therefore does not cite any of its dose points**
>    (earlier claims derived from it — "Baidu minimum at 0.4", "20.8% overshoot at 0.8" — are withdrawn as well).
>    **The dose curve in §2.2 now comes from Ascend only; the Baidu part of §4 keeps only the baseline cv and the `ce_ema` of 6 runs.**
> 2. **Added**: the cross-seed difference (5 seeds / 10 pairs, median 0.3620);
>    the plateau (**after about 60~80 steps the load distribution no longer moves beyond the noise**);
>    a two-way check of the cumulative-scope formula.
> 3. `PITFALLS` now has **24 items**.
>
> **The item below was corrected on 2026-11-20 and is carried forward:**
> the `L1` intervention effect **0.0599 → 0.1077**, and the `L1` ckpt-switch difference **0.1025 → 0.2493**.
> Reason: the old values were computed **without undoing `reorder_perm`**; every `L1` in this document is now
> computed after restoring the original expert order. The conclusions point in the same direction and are now stronger
> (see notes ③ and ⑤, and `PITFALLS` item 17).

## MoE Routing: Metric Blind Spots, and the Limits of Additive Bias

> Two questions:
> ① **Is the ruler you use to judge MoE routing any good?** (a precision comparison of cv and L1)
> ② **What can aux-loss-free additive bias — one scalar per expert — actually fix, and what can it not?**
>
> The second question has a provable answer, so it comes first.

---

## Abstract

Two things are widely adopted in MoE training:

- **Judgement**: using the coefficient of variation (cv) of expert load to argue that load is well balanced;
- **Intervention**: aux-loss-free additive bias — one scalar per expert, selecting with `TopK(scores + bias)` — to keep it balanced during training.

We test both on a 1.2B / 8-expert / top_k=2 model (single Ascend 910B4; everything reproducible).

### Main result: additive constant bias cannot restore routing diversity

**Claim**: if every token in a layer orders the experts identically (routing has collapsed to a single top-k set), then any additive intervention of the form `logit_e + b_e` with `b` independent of the token **cannot increase the number of active experts in that layer**. It can only change *which pair* is selected, never *how many* are selected.

The reason is one line of algebra: adding the same constants to every token only shifts the overall ordering, never the relative ordering between tokens.

Four independent pieces of evidence (same code, same data):

| Evidence | What we did | Result |
|---|---|---|
| Combinatorics | replaced the whole layer's bias with all-zero / random ±2 / monotone 0..14 | distinct `token→expert-set` combinations per layer **stayed at 1** |
| Scale-invariance | step size 0.2 → 2.0 (10×), both arms on segment A (130→226) | last-window active **2.11 → 2.07**; segment cv **0.2789 → 0.4889** (cards `aux_C1A` → `aux_G2A`) |
| Direction-invariance | global bias vs per-layer bias (both segment B) | last-window active 2.14 / 2.21 vs 2.11 with no intervention — same order |
| Mechanism | set bias by hand, read top-k | layer 4 flips with +0.2; layer 13 does not flip with ±2.0 on a single expert — when it flips it swaps experts, it does not add any |

**Control**: switching to aux loss (a gradient that depends on the token) raises the per-window active experts from 2.11 to **7.14~7.89** (aux from scratch, `card_aux_AUXFROM0`); continuing from the collapsed state gives 5.46~7.29 (`card_aux_LONG260`).
**⇒ The dividing line is not "global vs per-layer", it is "does the intervention depend on token identity".**

This boundary applies more broadly than to our own method: the aux-loss-free balancing used by the DeepSeek family and by several training frameworks is exactly `TopK(scores + correction_bias)` (e.g. the MindSpore hyper-parallel RFC uses `bias[i] += rate × sign(mean(load) − load[i])`).

### Secondary result: cv hides collapse

1. **Under the same intervention, cv and L1 do not move proportionally** — in the paired run cv differs by 1.4% (~19× its own noise) while L1 differs by 0.1077 (~215× the difference between two repeats); over long training cv moves 11% for L1 0.30 and 1% for L1 0.016 — **no stable ratio**.
2. **cv is a scalar and throws away the shape of the distribution** — `abN3_r2_s1` has cv **0.3555** with a max/min spread of **2.50×**, while `ag_dose_g02` has cv **0.2833** with a spread of **3.11×**. **The lower cv has the larger spread.**
3. **Run-to-run spread dwarfs the intervention effect** — across 5 seeds (10 pairs) `L1` falls in **0.2752 ~ 0.4736** (median **0.3620**) while the intervention effect is **0.1077**. **⇒ the lower bound of run-to-run spread is already 2.6× the effect.**
4. **After about 60~80 steps the load distribution stops moving** — but "stops moving" does not mean "healthy":
   in the same batch of data, the per-window active experts in `card_aux_BASE5` drop from **5.86 to 2.43** between step 20 and step 40, then lock at 2.14~2.18 from step 60 on;
   over that span the per-segment cv rises from 0.293 to 0.463 and stabilises. Another baseline (`bd_M0`) instead sits flat at cv 0.2753.
   **⇒ both are collapsed states, yet cv reads 0.27 in one and 0.46 in the other — it cannot tell which is better.**
5. **cv is almost unrelated to layer-internal balance** — the sign of the global load fraction agrees with the per-layer sign only **55.7%** of the time (4742 of 8512 slots over 38 windows; per-window range 46.0%~62.5%, median 56.7%).
   **⇒ This is statistically far from chance (about 10.5σ), but only 5.7 points above it — useless as a predictor of layer-internal balance.**

**Conclusion**: comparing routing metrics across runs is unreliable, mainly not because "training is stochastic" but because "every run starts from a different initialisation". And once the ckpt is fixed, cv still cannot say who carries the load — **it is invariant to expert permutation** — and, more importantly, it cannot say **how many experts are working at all**.

### Relation to the previous release

v0.2.x answered only question ① (metric precision). This release adds question ② and its proof, and redefines the "plateau": **the stability of a structure locked into collapse, not the convergence of training.**

---

## 0. Main Result: The Limit of Additive Bias

### 0.1 Claim and proof

Let `s_e(t)` be the router score of expert `e` for token `t`, and let the selection be `top-k over (s_e(t) + b_e)` with `b` independent of `t`.

For any two experts `i, j` and any two tokens `t1, t2`:

```
(s_i(t1) + b_i) - (s_j(t1) + b_j) = (s_i(t1) - s_j(t1)) + (b_i - b_j)
(s_i(t2) + b_i) - (s_j(t2) + b_j) = (s_i(t2) - s_j(t2)) + (b_i - b_j)
```

Subtracting the two cancels `b`: **the change across tokens of any pairwise score difference is independent of `b`.**

Hence: if all tokens in the layer already order the experts identically (the signs of `s_i(t) - s_j(t)` agree for all `t`), they still agree after adding `b` — every token selects the same top-k set.

**⇒ with `top_k=2` the number of active experts in that layer stays at 2.**

### 0.2 Premise and boundary

The premise is "all tokens order identically". This is not a corner case we picked:

- in the collapsed state we measure `unique_combos = 1` (all 4096 tokens choose the same pair);
- and that state does not budge for 260 steps (`aux_NOAUX260`: all 13 windows sit between 2.11 and 2.14).

**If tokens already differ in ordering, additive bias can shift the share distribution** — which is precisely why it works as *maintenance* in stable training. **The boundary only appears after collapse.**

### 0.2b A gap that has to be stated: "same result" is not "same preference" (added 2026-12-10 after external evidence)

The premise above is that all tokens **order identically**. We have to be honest about one thing: **what we measured is not that premise.**

What we measured is `unique_combos = 1` — all 4096 tokens **choose** the same pair. That is an observation at the **result** level.
It is **not equivalent** to "every token's full ordering is identical": two tokens can pick the same pair while differing in how they rank
the 3rd and 4th experts, and by a small margin — a case where an additive bias can flip a boundary.

**⇒ Verifying the premise directly would require recording every token's score against every expert, not just the counts. We did not do that.**

Wending Wang (Sichuan University) supplied a control that exposes this gap explicitly:

```
PMR-V3, layer 2, 2048 tokens:
  price zeroed       all tokens choose the same pair      (at the result level: identical to our collapsed state)
  price restored     the four experts receive 884 / 1174 / 960 / 1078   (coverage 2 -> 4)
```

**⇒ Two states that are identical at the result level can respond completely differently to an additive term.**
**⇒ "Collapse" is not binary: it is a range from "preference differences survive but cannot cross the top-k boundary" to "preference differences are gone".**

**So the empirical statement in this document should be read as:**

```
Cannot claim: tokens in our model order identically (never measured)
Can claim:   on our model, scaling the bias 10x still did not raise coverage
             => the differences were small enough that 10x bias could not flip a top-k boundary
```

Those two statements have very different strength. The first is the premise of the proof; the second is an empirical bound.
**The proof establishes what follows from the premise; the measurements give the bound. Reading them as one claim overstates the result.**

---

> **A convention note (added 2026-12-11)**: 2.11 uses `active = (counts > 0).sum()`, so a single
> token counts as "active". Recomputed with a **≥1% dispatch-share** threshold, the per-layer active
> count is **2.04 in all 13 windows**; the smallest non-zero share per layer drops to **0.0006%**
> (about **8 tokens** out of ~1.31M dispatches per window).
> **⇒ The whole 0.07 gap between 2.11 and 2.04 is a handful of tokens.**
> **⇒ Wherever this document says "2.11" in a comparison with external data, 2.04 belongs beside it.**

### 0.2c Measuring "discrimination" directly (minimal MoE + 1.2B verification)

The previous section said that verifying the premise needs per-token per-expert scores. This section supplies that measurement.

**Method**: a self-built minimal MoE (D=256 / 6 layers / 8 experts / top-2 / synthetic corpus), driven into collapse by
degenerate data (random inputs, fixed target), with router logits recorded per layer. Three quantities:

```
margin  = logit gap between rank 2 and rank 3 (the flip boundary at top_k=2)
agree1  = fraction of random token pairs sharing the same argmax
agreeF  = fraction of random token pairs with an identical full ordering
```

**Result 1: under collapse the margin barely moves; what moves is argmax agreement.**

| State | active | cv | agree1 | median margin |
|---|---|---|---|---|
| 8 clusters (spread) | 8.00 | 0.040 | 0.126 | 0.195 |
| degenerate (collapsed) | 3.67 | 0.310 | **0.731** | 0.109–0.181 |

**⇒ Collapse is not "tokens lost the ability to discriminate"; it is "the boundary is still there, but everyone lands on the same side".**
**⇒ agree1 jumps from 0.126 to 0.731 while the median margin hardly changes.**

**Result 2: static injection vs closed-loop updates — the difference is essential**

**Be clear about which is measured.** Fixing a checkpoint, adding the bias once and reading coverage
from one forward pass is **static injection (open loop)**. Updating the bias every training step from
the measured load is a **closed loop**. They behave completely differently.

**(a) Static injection**: sweeping a per-expert bias over the collapsed state, each dose reset independently:

| bias | active | agree1 | median margin |
|---|---|---|---|
| 0.0 | 3.67 | 0.715 | 0.109 |
| 0.3 | **4.33** | 0.710 | 0.268 |
| 0.5 | 4.17 | 0.740 | 0.280 |
| 1.0 | 3.67 | 0.688 | 0.323 |
| 2.0 | 3.17 | 0.679 | 0.176 |

**Under static injection agree1 stays in 0.68–0.74 throughout — a one-shot bias does not change token
agreement, it only shifts the whole population toward another set of experts. Coverage tops out around
+8% and then reverses.**

**(b) Closed loop**: updating every step by `Δb = γ·sign(1/E − load share)`, 400 steps:

| γ | final active | mean accumulated bias |
|---|---|---|
| 0 (no bias) | 4.00 | 0 |
| **0.05** | **8.00** | 1.56 |
| 0.2 | 6.83 | 18.35 |
| 0.5 | 4.67 | 16.52 |

**⇒ The closed loop opens coverage from 4.00 to 8.00 (+100%), while static injection manages +8%.**
**⇒ The difference is not "pushing harder" but "adjusting continuously": a loop re-derives the direction
from the current load every step, an open-loop dose is fired once. That is the distinction between
feedback control and a one-shot correction.**

**⇒ This corrects an earlier statement here**: it is wrong to say "a shared additive bias cannot disperse".
Statically it cannot; in closed loop it can. Wending Wang's framing of load balancing as feedback control
is directly supported by this experiment.

**The loop has a window too**: at γ=0.2 the accumulated bias passes 18 and coverage falls back to 6.83;
γ=0.5 is worse. **⇒ Excessive feedback gain destabilises just as an excessive one-shot dose does.**

**Supplement: this was also verified at 1.2B (same code / data / seed)**

Four arms (single Ascend 910B4, 20-minute windows; step counts differ because per-step overhead differs):

| arm | mode | steps | global cv | per-layer active |
|---|---|---|---|---|
| no intervention (γ-step=0) | baseline | 154 | 0.2202 | 2.07 / 8 |
| sber (γ=0.2, session boundary) | sber | 162 | 0.2503 | 2.04 / 8 |
| closed loop (γ-step=0.05, every step) | baseline | 116 | 0.1545 | 2.75 / 8 |

**⇒ baseline 2.07 → closed loop 2.75 (+33%). The direction matches the minimal model, but the magnitude
is only 1/3 of it (+100%).**
**⇒ sber's 2.04 matches NOAUX260's 2.04 (≥1% convention) exactly — changing data, scale, or step count
does not move coverage under sber.**
**⇒ The gain is uneven: per-layer [8,5,5,3,2,...] — layer 0 opens to 8, most others stay at 2–3.**

Limits: single seed; unequal step counts (116–162); per-layer values are from the last step's 28 layers.

**Why it cannot simply be extrapolated**: the effective gain of a closed loop depends on the logits scale
(see the conversion in 0.2b), and the 1.2B scale differs a lot from the minimal model. "0.05 is optimal on
the minimal model" does not automatically apply at 1.2B. We ran γ=0.05 at 1.2B: the direction holds,
the magnitude is much smaller.
**Result 3: token-dependent vs token-independent differs by more than 15×.**

Using this repository's real 1.2B cards (cumulative convention):

| Intervention | active |
|---|---|
| no aux (`aux_NOAUX260`) | 2.14 |
| additive bias 2.0 (`G2B`) | 2.18 |
| aux (`aux_A0`–`A3`, token-dependent) | **8.00** |
| aux from step 0 (`AUXFROM0`) | 7.96 |

**⇒ aux lifts coverage from 2.14 to 8.00 (+274%); a shared bias manages +18% at most.**
**⇒ Whether tokens can be spread apart depends on whether the intervention is per-token, not on dose.**

**Result 4: equal coverage with a 2.1× cv difference (and the reverse).**

```
active all 8.00: aux_A1 cv 0.170 / aux_A2 cv 0.283 / aux_A0 cv 0.362   => cv differs 2.1x
cv nearly equal:  NOAUX260 0.272 (active 2.14) / aux_A2 0.283 (active 8.00) => coverage differs 3.7x
```

**⇒ Evidence in both directions: cv and coverage are independent dimensions and cannot substitute for each other.**

**What this means for our own result**: v0.3.0 used "a 10× bias did nothing" to support "additive bias cannot help".
On this evidence the 10× dose had already **passed the useful window** and landed in the region where coverage falls back —
that was a design flaw, not evidence. The real evidence is Result 3: under matched conditions aux reaches 8.00 while a
shared bias tops out at 4.33.

**Data and scripts**: `token区分能力与偏置窗口-20261211.md` (project folder, not shipped with the package).

---

**Why the measurement reads 2.11 rather than exactly 2.00** (the proof above says "always 2" while the measured number is 2.11 — here is why):

- **25 of 28 layers are exactly 2** (fully collapsed, a single combination in that layer);
- **3 layers read 3** (layers 0, 2 and 5) because some of their tokens pick a second combination;
- averaged over the package, **expert dispatches** outside the layer's top-2 account for only **0.88%** (about 1.76% in token terms, since each token contributes 2 dispatches); but that 0.88% is highly uneven — **layer 5 alone contributes 24.6%**, about **49.2%** in token terms, i.e. nearly half of that layer's tokens switch to a second combination, while the rest are near zero.

**⇒ In other words, collapse is not "100% single combination"; it is "almost all layers locked, a couple with a little slack". Layer 5 sends nearly half its tokens (49.2%) to a second combination and still ends up with only one extra expert (3 instead of 2).**
**⇒ The magnitude of that "slack" has to be stated: outside layer 5, the tail is single-digit to tens of tokens
(smallest share 0.0006%). That is **not the same scale** as the external case (Wending Wang's zero-price
state, where the least frequent expert held 0.17% and 7–132 dispatches) — our tail is roughly **300× finer**. **
**⇒ 2.11 = 2 + 3/28: it reflects "three layers each picked up one expert", not "the average layer uses 2.11 experts".**
**⇒ The proof states the bounding form (exactly 2); the measured 2.11 is the boundary case, not a counter-example.**

### 0.3 Additional observations

**(a) Pushing a single expert is not enough.** Raising one expert's bias to +2.0 leaves layer 13's top-2 unchanged; only "−1.0 on the layer's hot experts, +1.0 on the rest" (true direction ×5) flips it — and the result is a different pair, still 2 active experts. In layer 4, +0.2 already flips it.

**⇒ the required magnitude differs by more than 10× across layers** (`min(rank2 − rank_k)` ranges from 0.016 to 2.26), but **regardless of magnitude, all it does is swap experts**.
(A zero-cost check: replacing the whole layer's bias with all-zero / random ±2 / monotone 0..14 leaves the total number of combinations across 28 layers at **28~29** — that is, 1 per layer, 2 in a few layers, consistent with "always 1" in §0.1.)

**(b) Control table (same base ckpt `card_aux_BASE5`; bias arms are 226→322, aux/no-intervention arms are 130→390).**

Both conventions are listed — "cumulative" is the union **within that segment** (counters reset per segment), "last window" is what was actually in use at that moment:

**⚠️ Window lengths differ**: **rows 2~4** are 96-step segments (226→322); **rows 1 and 5** are 260-step segments (130→390).

("Last window" means the final `cv_trace` point that carries `layer_counts_window`; the exact step depends on the card — step 306 for all three segment-B cards, step 390 for the two 260-step cards.)
**Only compare within the same segment** (among rows 2~4, and the absolute magnitude of rows 1 and 5); do not scale across window lengths (see §7, hard condition 2).

| Group | Card / range | Cumulative active | Last-window active | Segment cv |
|---|---|---|---|---|
| no intervention | `aux_NOAUX260` 130→390 | 2.14 | **2.11** | 0.272 |
| additive bias 0.2 (global) | `aux_C1B` 226→322 | 2.18 | **2.14** | 0.158 |
| additive bias 2.0 (10×) | `aux_G2B` 226→322 | 2.18 | **2.14** | 0.382 |
| additive bias 0.2 (per-layer) | `aux_P1B` 226→322 | 2.21 | **2.21** | 0.328 |
| aux loss 0.01 | `aux_LONG260` 130→390 | 7.86 | **6.36** | 0.143 |

**⇒ the last-window active count of the first four rows stays at 2.11~2.21 while segment cv ranges from 0.158 to 0.382 (2.4×).**
**⇒ cv alone would suggest the 0.158 row is far better; in fact their active-expert counts are identical.**

### 0.4 What this is good for

If you use aux-loss-free balancing:

1. **It cannot rescue a layer that has already collapsed** — that needs a structural measure (redundant experts / reordering / routing capacity), not a larger bias.
2. **cv will mislead you**: a better cv may only mean "a different set of experts", not "more experts working".
3. **Suggested instrumentation** (three lines):

```python
active = (expert_counts > 0).sum(-1)                     # active experts per layer (sum over the expert axis)
top_share = expert_counts.max(-1).values / expert_counts.sum(-1).values
log("moe/active_experts", active.float().mean())
log("moe/top_share_p90", top_share.float().quantile(0.9))
```

The first reveals collapse (2 vs 8); the second separates "most layers slightly off" from "a few layers far off".

---

## Repository Layout

```
README.md              this document
REPRODUCE.md           reproduction guide (three hard conditions + minimal steps)
PITFALLS.md            the pitfalls we ran into (27 items)
metrics.py             minimal implementation of cv / L1, runnable as is
make_figures.py        reproduces the three figures
check_pair.py          pre/post checks for the paired experiment (the package's main tool)
README.en.md           English version
data/                  experimental data (session cards + summary tables + probe scripts)
figures/               the three figures
LICENSE.md             CC BY 4.0 (data/text) + MIT (code)
AI-COLLABORATION.md    AI-collaboration statement (who did what, which mistakes the AI made)
PITFALLS.en.md         English version of PITFALLS.md
REPRODUCE.en.md        English version of REPRODUCE.md
REFERENCES.md          references and citation format
REFERENCES.en.md       references and citation format (English)
AI-COLLABORATION.en.md English version of the AI-collaboration statement
MANIFEST.sha256        content hashes of every file in the package (for verification)
METRICS-SCOPE.md       supplement: what cv / entropy / top1 / L1 each do and do not see (Chinese)
METRICS-SCOPE.en.md    the same supplement (English)
```

> The tree's annotations are translated here; file and directory names are verbatim.

---

## 1. The Two Metrics

```python
cv(x)    = std(x) / mean(x)                      # degree of dispersion, dimensionless
L1(a, b) = sum(|a[i] - b[i]| for i in range(E))  # distance between two share distributions
                                                 # precondition: a and b are share vectors summing to 1, range 0~2
```

> The actual `metrics.py` in this repository has Chinese comments; the block above is translated for readability.

| Metric | Under permutation | What it reflects | Units |
|---|---|---|---|
| **cv** | **permutation-invariant (insensitive)** | the **degree** of imbalance | dimensionless |
| **L1** | **sensitive** | **who** carries the load | share (0~2) |

**"Expert 0 takes 40% / expert 7 takes 5%" and "expert 0 takes 5% / expert 7 takes 40%" have exactly the same cv.**

---

## 2. Three Pieces of Evidence

### Platforms

| Platform | Accelerator | Software stack | Platform characteristics relevant here |
|---|---|---|---|
| AtomGit | Ascend 910B4 (32 GB HBM) | PyTorch 2.9.0 + torch_npu 2.9.0, CANN 8.5.0 | 1e-4~6e-4 run-to-run non-determinism |
| Baidu AI Studio | Iluvatar BI-V150S (32 GB) | PyTorch 2.4.1 + corex, IX-ML 4.3.8 | **bit-deterministic**; fp64 statistics are 0 (see note ①) |

> These two platform properties directly support two claims in this document:
> ① **the noise floor is a property of the platform** → signal-to-noise ratios are not comparable across platforms (see §3);
> ② fp64 statistics on Baidu are 0 → `RouteStats` now uses int64/fp32 counters (see note ① and PITFALLS item 7).

> **Note ① (a record of what we observed, not a claim about the platform)**
> Under the platform configuration given in this repository, when we computed load statistics with `torch.float64`
> the results were always 0 and no exception was raised. **We have not located the root cause** —
> it may come from the environment, the driver, a library version, or from how this repository uses them.
> **We make no assertion about the platform on this basis; please open an issue if you need reproduction details or a minimal case.**
>
> **This does not affect any conclusion in this document**: `RouteStats` has been switched to `int64`/`float32` counters,
> so all metrics **bypass the fp64 path** (see PITFALLS item 7).

Measured throughput (2048×2048 matrix multiply, not nominal values): Ascend bf16 207.9 TFLOPS; BI-V150S bf16 92.6 TFLOPS.

### 2.1 Paired: one intervention moves cv by 1.4% but moves L1 by 215× the noise

> **Data date**: 2026-11-17 (Ascend) | **Conditions**: fixed ckpt (one file, copied twice) | single platform.
> Raw cards in `data/session_cards/card_pair2*`.

We copied the same ckpt twice, added 0.2 to the router bias in one copy and left the other untouched, and trained each for 129 steps (`pair2A/2B` both go 127→256).

| | L1 | cv |
|---|---|---|
| intervention vs no intervention | **0.1077** | 0.3899 vs 0.3955 (difference 0.0056, i.e. 1.4% relative) |
| **this group's own noise** (A1 vs A2, two independent runs) | **0.0005** | **0.0003** |
| reference: another group, 5 repeats | 0.0001 ~ 0.0006 | range 0.0004 (that group's cv≈0.205) |
| **signal-to-noise ratio** (effect ÷ this group's own noise) | **215×** (0.1077 ÷ 0.0005) | **~19×** (0.0056 ÷ 0.0003) |

> **Note the denominator**: the "within-group noise" of both L1 and cv is taken as **this group's own difference between two repeats**
> (A1 vs A2); we do not mix in the 0.0004 of the other group (the one with cv≈0.205) — the two differ in cv magnitude, and mixing them would give the wrong ratio.


![Paired experiment](figures/fig2_pair.png)

**This is the hardest piece of evidence in this document**: the two groups start from an identical point, the only difference is those 8 bias numbers,
and yet L1 amplifies the difference 215×, while cv amplifies it only 19× (a change of 0.0056, i.e. 1.4% relative).

### 2.2 Intervention-strength scan: how cv and L1 respond

> **Data date**: Ascend 2026-11-17; Baidu 2026-11-18 | **Conditions**: fixed ckpt |
> **the dose curve is Ascend only; Baidu contributes the baseline value only** (its dose points have unverified provenance, see below).
> Raw cards in `data/session_cards/card_dose_*` and `card_baidu_d*`.

We scanned gamma on the same ckpt (96 steps each):

| Platform | Control cv (same window) | γ=0.1 | γ=0.2 | γ=0.4 | γ=0.8 | Shape |
|---|---|---|---|---|---|---|
| Ascend | 0.1978 | **0.1125** | 0.1287 | 0.1639 | — | non-monotonic (U-shaped, minimum at 0.1) |
| Baidu | **0.2674** (baseline) | — | — | — | — | **dose points unverified, no conclusion drawn** (see below) |

> ⚠️ **The Baidu dose scan (2026-11-18) has no archived logs, so the injection vector and
> statistical scope used at that time cannot be verified. This document therefore does not cite its dose points.**
> A controlled comparison on 2026-11-20 (**source cards `card_bd_M0` / `MC` / `M2` / `M4`**, same base, same 96-step window)
> showed that on a different base the same γ can move cv in the opposite direction (`cv` rises from 0.2753 to 0.3403 at γ=0.2). **This further indicates that "optimal dose"
> cannot be extrapolated across bases.**

⇒ **On Ascend, once γ passes 0.1 the improvement shrinks**: `cv` climbs back from `0.1125` (γ=0.1, the minimum) to `0.1287` (0.2) and `0.1639` (0.4), **but stays below the baseline `0.1978`**.
**This document has no verified data point where the intervention pushed `cv` above the baseline** — the Baidu γ=0.8 point once observed has unverified provenance (see above) and is not used.

> ⚠️ **On Ascend this response is non-monotonic (0.1978 -> 0.1125 -> 0.1287 -> 0.1639). The Baidu dose points are unverified and no conclusion is drawn from them.**
> **Nothing about any "platform regularity" can be concluded** — the baselines behind the two controls are in different states, see Section 5.
> The two sides also differ in **baseline imbalance** (cv 0.19 vs 0.27), and **this experiment does not disentangle platform from control**.

### 2.3 Long training: cv and L1 move in the same direction, but not proportionally

> **Data date**: 2026-11-16 (Ascend, 800 steps) | **Conditions**: two sessions of a single run (same ckpt chain) | single platform.
> Raw cards in `card_ag_long_s1/s2`.

> **⚠️ Statistical scope**: `s1` in this section is `0→408` (trained from scratch, no history); `s2` is a continuation.
> **No cross-batch comparison in this repository mixes the two scopes**: continuation cards before 2026-11-19 are "cumulative",
> those after are "this session only", and the two are not directly comparable.

> **Note ② (data provenance)**: the 8-dimensional expert-load array for `step0` in this section (used to compute L1 = 0.3009)
> survives only in `data_for_figures.json`; **there is no corresponding raw session card**, so it is summary-layer data.
> Please check against that file; every other datum has a card. **This is the only place in this document where the first-level provenance is missing.**

**Experimental conditions (required for reproduction)**: `router_mode=none`.
The `none` mode does not call `reorder_experts`, so `expert_load` keeps the **original index order**.
Under the `sber` mode, the reorder at the end of the session permutes the array in descending load order — **the phenomenon then cannot be observed directly**.

800 training steps (this run consumed 53.54 M tokens):

| Interval | cv change | L1 |
|---|---|---|
| first 400 steps (step0 → s1) | 0.3093 → 0.3432 (**+11%**) | **0.3009** |
| last 400 steps (s1 → s2) | 0.3432 → 0.3465 (**+1%**) | **0.0164**<br>(card value 0.0082, see note ③) |

> **Note ③ (the statistical scope of `s2`)**: `s2` was continued from `s1`, so the `expert_load` in its card is
> **cumulative over (history + this session)** (408 steps of `s1` + 409 steps of this session), not this session alone.
> Back-solving with `sess/(base+sess) = 409/817 = 0.501` gives a **true L1 for this session of about 0.0164** (the card value 0.0082 × 2).
> `s1` was trained from scratch and **has no history**, so its `cv` and `L1` are unaffected.
>
> **⇒ The table in this section uses 0.0164 and notes the card's original value. This is the only number in this document that needs a scope correction.**

![Rotation](figures/fig3_rotation.png)

**An 11% change in cv corresponds to L1 0.30, and a 1% change to L1 0.016 — there is no stable proportional relationship between them.**
(Dividing the **absolute change in cv** by the repeat range of cv, `4e-4`: the 11% stretch is `0.0339/4e-4` = **85×**, the 1% stretch is `0.0033/4e-4` = **8×**; both stretches exceed the noise.
**These are multiples in cv; the L1 values for the same two stretches are 0.3009 and 0.0164, a different quantity.**)

## 3. Precision: The Noise Ruler

> **Data date**: Ascend 2026-11-17 (5 repeats); Baidu 2026-11-18 (2 repeats).
> **Note**: an earlier measurement (2026-11-15) on a different configuration gave a cv fluctuation of ±20%;
> that batch **did not fix the ckpt**, so it should not be placed alongside this table — it shows that
> "runs are not comparable across runs", not "noise within the same ckpt".

| Setting | Conditions | L1 | cv |
|---|---|---|---|
| within one ckpt, Ascend 5 repeats | **fixed ckpt** / single platform | 0.0001 ~ 0.0006 | range 0.0004 |
| within one ckpt, Baidu 2 repeats | **fixed ckpt** / single platform | **0.0000 (bit-identical)** | identical |
| **switch to another seed** (different init) | across runs / **Baidu only** | **0.2752 ~ 0.4736**<br>(5 seeds, 10 pairwise, median 0.3620) | cv spread 0.12 |
| **switch to another ckpt** (two different 130-step baselines, each continued) | across runs / single platform | **0.2493 (N=1)** | — |
| **switch to another ckpt** (two independent trainings) | across runs / single platform | **0.5638 (N=1)** | — |
| ~~cv ±20% (2026-11-15)~~ | **across runs** / ckpt not fixed | — | **±20%** (not to be placed alongside this table) |

![Noise ruler](figures/fig1_noise_scale.png)

> **Note ④ (the provenance of `0.2493`, which must be stated)**:
it comes from `L1(rep5_rep1[130 steps], phase_pt130_a[128 steps])` — **the two windows differ by 2 steps**,
so strictly speaking it does not satisfy hard condition 2 of REPRODUCE in this package. **The contribution of the window mismatch is estimated from measurements inside the package**: `card_ceTime` (84 steps) / `ce85` (85 steps) / `ce96` (95 steps)
are three runs on the same baseline with the same seed (all status ok); measured, **a 1-step difference gives L1 ≈ 0.0005 and 10 steps ≈ 0.0024**
(~2.5e-4/step) ⇒ **2 steps is about 1e-3, i.e. about 1% of 0.2493**.
Estimating more conservatively from the slope over the first 408 steps (0.3009/408 ≈ 7.4e-4/step): 2 steps ≈ **1.5e-3 (1.5%)**.

**⇒ The conclusion is unaffected, but this number should be read as "an estimate containing at most ~1.5% window contamination", and we could not find a same-window pair.**

> **Note ⑤ (where the second number, 0.5638, comes from)**:
> `L1(card_1118_base_a, card_1118_base_b) = 0.5638`.
> Both runs are `router_mode=none`, `0→130` steps, same seed and configuration,
> with `reorder_perm=null` (`none` mode does not reorder, so **no permutation undo is needed**).
> Both cards are in `data/session_cards/` and can be checked directly.
>
> **⚠️ This number says one thing only: two identically configured runs trained from scratch for 130 steps
> can differ by 0.5638 in load distribution.**
> **It is an observation about one pair of runs, not a "typical cross-run value".**
> (Their `cv` values are 0.4671 / 0.3516; 0.4671 is higher than every later base's `cv`,
> so it should be read as one sample from the tail.)
>
> **Note ⑥ (the 10 seed pairs, added 2026-11-20)**:
> On Baidu, 5 seeds (101~105) were each trained from scratch for 130 steps; comparing all pairs gives 10 `L1` values:
> `0.2752 / 0.2855 / 0.3266 / 0.3451 / 0.3607 / 0.3634 / 0.3851 / 0.4303 / 0.4705 / 0.4736`,
> **median 0.3620, mean 0.3716**. All five cards are in `data/session_cards/` and all have `perm = null`.
>
> **⇒ The load movement caused by "switching to another seed" has a median `3.4×` the intervention effect (`0.1077`);**
> **even the smallest pair (`0.2752`) is `2.6×` it.**
>
> ⚠️ **Caveat 1**: 4 of the 10 pairs use the same `seed101` as reference and are therefore **not independent**;
> the independent sample is **5 seeds**, not 10 distances. Reporting "5 seeds, 10 pairwise distances" is more honest than "`N=10`".
>
> ⚠️ **Caveat 2**: the `seed101` card came from the **old statistics scope** (before 2026-11-19, where resuming added
> historical counts); the other four seeds came from the **new scope** (with `FIX 2026-11-19`, zeroing on resume).
> **These runs are from scratch, and the two scopes should not differ there** — and this was verified: the old `seed101`
> card and a new same-seed card are **bit-identical** (`L1 = 0.0000`, `cv 0.2626`). So the 10 pairs are comparable,
> but a reader checking this themselves should know that layer exists.


## 3a. Plateau: after about 60~80 steps the load distribution no longer moves beyond the noise

> **⚠️ Note: this "plateau" is not convergence — it is lock-in.**
>
> The three runs in this section are all **no-intervention** baselines (no aux loss, no bias); their `cv` does settle at 0.2753 after 60~80 steps (adjacent windows differ by 0.0001).
>
> **But "cv is stable" is not the same as "the structure is static".** Per-window data from another no-intervention baseline (`card_aux_BASE5`) shows:
> the per-layer active-expert count drops from **5.86 to 2.43** between step 20 and step 40, then locks around 2.18 from step 60 on —
> while that same run's segment `cv` rises from **0.293 to 0.463** and then stabilises.
>
> **⇒ Both runs collapsed, yet cv reads 0.27 in one and 0.46 in the other. This is exactly the "cv cannot tell which is better" point of §0.**
>
> **⇒ "the distribution stops moving" = "each layer has only 2 experts working, and they no longer change".**
> **⇒ This is not good news. It is another way of saying "the model collapsed early in training and locked in".**
>
> See §0 and the main claim in the Abstract. The raw observations in this section still stand; the **interpretation** has been corrected.

> **This section addresses an obvious objection: are your negative conclusions only because training was too short?**

**The same base (`seed=101`, same configuration), trained from scratch for three lengths, looking at the per-segment window `cv`:**

| Length | `cv_every` | per-segment window `cv` |
|---|---|---|
| 130 steps | **20** | `1~20`: 0.2427 -> `21~40`: **0.3286 (+35.4%)** -> `41~60`: 0.2800 -> `61~80`: **0.2754** -> `81~100`: 0.2753 -> `101~120`: 0.2753 -> `111~130`: 0.2753 ⚠️ |
| 400 steps | 50 | `1~50`: 0.2542 -> `51~100`: 0.2754 -> from `101~150` on: all 0.2753 |
| 800 steps | 100 | `1~100`: 0.2599 -> from `101~200` on: all 0.2753 |

**⚠️ With the three side by side, the first has the finest resolution (20 steps), and it is the one that shows what actually happened early on:**

> **The real shape is "rise -> overshoot -> fall back -> stable":**
> `cv` reaches **`0.3286` in the `21~40` segment (19% above the final value)**, falls back to `0.2800`, is `0.2754` at `61~80`, and is constant at `0.2753` from `81~100` on (**the `0.2754` vs `0.2753` difference is within the noise**).
>
> **The first 60~80 steps are not a "slow convergence" — they are an overshoot followed by a fall-back. A 50-step window averages that overshoot away —**
> **looking only at 50/100-step windows suggests the first 50 steps sat smoothly at `0.2542`, which is not true.**

**⚠️ About the last two points**: the final `cv_trace` entry is aligned to `end_step` (130), and 130 is not a multiple
of `cv_every=20`, so `111~130` **overlaps `101~120` by 10 steps** — both read 0.2753, so the conclusion is unaffected,
but a reader reconstructing the windows will see the overlap.

**(This is exactly what `PITFALLS` item 24 warns about: the same `step` index with a different `cv_every` is a different window.
This section originally described, with 50/100-step windows, a process that only a 20-step resolution reveals; it was corrected after review.)**

**Stronger evidence: back-solve two window distributions 400 steps apart and compare them directly.**

```
window 131~400 (back-solved): 0.1428 0.1071 0.0892 0.0714 0.1250 0.1429 0.1428 0.1786
window 400~800 (back-solved): 0.1428 0.1071 0.0893 0.0714 0.1249 0.1428 0.1429 0.1785
L1 = 0.0005
```

> **400 steps apart, and the shares of all 8 experts are essentially unchanged one by one (`L1 = 0.0005`).**
> **The median for "switching to another seed" is `0.3620` — the movement caused by 400 steps of training
> is `0.14%` of that (about `1/700`).**

**Over the same interval, task quality improves:**

```
ce_ema:  step 130: 9.0245  ->  step 400: 8.9512  ->  step 800: 8.9088   (down 0.116)
```

> **=> The model is learning; the load distribution does not follow.**
> **In these runs, what determines the load distribution is the initial condition and the first few tens of steps, not the training length.**

**Source cards**: `card_bd_M0` (`cv_every=20`), `card_bd_long400` (`cv_every=50`), `card_bd_long800` (`cv_every=100`),
all under `data/session_cards/`. **Back-solve method**: invert `(n1·L1 + n2·L2)/(n1+n2)` on the two cumulative distributions
to recover the later window, then cross-check against that card's `cv_trace` (the recovered window's `cv` agrees with
the `cv_trace` reading to within 2.5e-4).

**(`cv_trace` and `expert_load` have different scopes: `cv_trace` is per-segment windows, `expert_load` is the
cumulative average over the whole from-scratch run. Every window `cv` in this section comes from `cv_trace`;
we do not mix the two scopes here.)**

---

**⚠️ Two further points must be stated:**
1. **The level of reproducibility is a property of the platform**: Ascend has 1e-4~6e-4 of run-to-run noise,
   whereas the same code on Baidu is **bit-deterministic**. The "signal-to-noise ratios" in this document therefore hold only within their own platform and are **not comparable across platforms**.
2. **"A ckpt switch costs 0.25" was measured on only one pair** (same day, two different 130-step baselines, each continued); the direction is consistent but **N=1**.

---

## 4. A Side Result: the Bias Changes the Load Without Changing Task Quality

> **Data date**: Ascend 2026-11-17; Baidu 2026-11-18 | **Conditions**: fixed ckpt |
> **the dose curve is Ascend only; Baidu contributes the baseline value only** (its dose points have unverified provenance, see below).

| Platform | Intervention | cv | ce_ema |
|---|---|---|---|
| Ascend | 5 dose levels (0~0.4) | 0.1978 → 0.1125 (**-43%**) | spread **0.0002** (range across the five groups) |
| Baidu | (dose points unverified, see §2.2) | — | **`ce_ema` spread across 6 groups: `9e-4`**<br>(`c1/c2/d01/t1/d04/d08`: 8.9491 / 8.9491 / 8.9487 / 8.9491 / 8.9486 / 8.9482) |

**Across both platforms' records there is no measurable association between "load balance" and "language-modelling quality".**

> **Why this does not depend on the Baidu dose points**: it uses the `cv` and `ce_ema` **recorded** for each run,
> not the "intervention strength". Even if the injection vector of some batch has unverified provenance,
> **its `cv` and `ce` are still real recorded values** — across the 6 runs `cv` ranges from 0.1456 to 0.3229 (a spread of 0.177),
> while `ce_ema` moves only within 9e-4.

---

## 5. Scope: this document does not claim that "a universal intervention strength exists"

**This document answers one question only: which of `cv` and `L1` sees the allocation. It does not answer "what intervention strength should be used" - that is separate work, outside this package scope.**

So this document does **not** claim that:

- some optimal intervention strength exists;
- that strength can be extrapolated across bases or platforms.

**The one strength-related fact**: on this one Ascend base, every γ in 0.1~0.4 produced a **measurable** load change
(`cv` 0.1125 / 0.1287 / 0.1639, baseline 0.1978).
**That is enough to support the experimental design - "we can produce a measurable change in allocation" - but not enough to support any conclusion about an "optimal value".**

> ⚠️ **One observation that must be stated**: on another `base`, the same `γ` can move things in the opposite direction
> (source cards `card_bd_M0` / `MC` / `M2` / `M4`, same base, same 96 steps; at `γ=0.2`, `cv` rises from 0.2753 to 0.3403).
> **This is the empirical basis for not claiming a universal strength**, but it belongs to a separate line of work
> ("how to change the load") and this document does not pursue it — **it is noted here only as a pointer for later versions.**

---

## 6. Related Work

### 6.0 Source of the Method (Required Reading)

The practice used here — "add a load-dependent bias to the router and push the load flat during training" —
is **aux-loss-free load balancing**, from the **DeepSeek-V3 technical report [3]** (arXiv:2412.19437)
https://arxiv.org/abs/2412.19437

> See step 3 of REPRODUCE.md. **This document does not propose the method; it measures "which metric should be used to evaluate it".**


### 6.1 Independent evidence that routing is sensitive to training conditions

**[1] MoE Pretraining: Parallelism Layout Changes the Model, Not Quality** (arXiv:2611.15271, 2026-11-11)
https://arxiv.org/abs/2611.15271

That paper runs a set of experiments complementary to ours:
- **changing the parallelism layout** mid-training leaves **model quality unchanged** but **changes the model itself**
  (the final prediction difference is about **80%** of that from changing the seed, with **>90% of routing decisions flipped**);
- the flips concentrate in **near-tie tokens** (boundary samples);
- the **timing of the switch** matters: switching at 84% of pretraining has almost no effect.

**Relation to this document**: they show "change the parallelism layout → routing changes a lot, quality does not";
we show "**change the ckpt (same seed / same configuration / same data) → the load distribution differs by **0.25 (two continuations on the same day) to 0.56 (two independent trainings)** — larger than the intervention effect of 0.11 we want to measure**".
Both point to the same thing: **routing state is extremely sensitive to training conditions, while task quality is not.**

> This also explains why we insist that "you must lock onto that one specific ckpt file" —
> changing the parallelism layout and running training once more are, in effect, disturbances of the same kind.

### 6.2 Irreproducibility of Routing Itself

**[2] Even under identical conditions, repeated forward passes can choose different experts** (arXiv:2510.11370)
https://arxiv.org/abs/2510.11370

That paper suggests recording the routing distribution and replaying it, rather than assuming the forward pass is deterministic.

**Relation to this document**: what we measured are **within one ckpt** differences that are extremely small
(Ascend 1e-4~6e-4; Baidu 0, bit-identical),
consistent with "even identical conditions can diverge" — **and we provide the magnitude**.

### 6.2b The 2026 cluster: a dozen papers pointing the same way (new in this release)

This section is for other people, not for us.

In the second half of 2026, at least a dozen independent papers argued from different angles that **judging MoE routing by load share alone is not enough**. They barely cite each other, so a reader has no easy way to see that this is a direction rather than a dozen isolated complaints. Collected here to save the search.

| Paper | In one line | Relation to this work |
|---|---|---|
| [130] *Routing in Gradient Space: Balanced Usage Is Not Expert Specialization* (arXiv:2609.36724) | Load can be spread evenly while incompatible training signals are pushed into the same experts | **Same claim**: balanced usage is not specialization |
| [131] *Rethinking MoE Load Balancing as Feedback Control* (arXiv:2611.09252) | Treats the per-expert routing bias as a control input and load deviation as control error; notes earlier work was evaluated only on stationary data | Gives our boundary a **control-theoretic frame**: we prove the case where control error stays zero |
| [132] *Exact Quantile Balancing and Load-Error Injection for Mixture-of-Experts* (arXiv:2609.28053) | Exact quantile balancing; notes that token-independent expert bias cannot ensure microbatch-level balance | **Same boundary**, one step less extreme than ours (we take full collapse) |
| [133] *When Load-Balancing Goes Too Far: Expert Pruning in Over-Dispersed MoE* (arXiv:2609.04453) | Over-balancing makes tokens nearly uniform and **destroys the importance signal** | **Closest to us**: the better the balance, the less the routing carries |
| [134] *Spectral-MoE: Heterogeneous Per-Layer Expert Utilization* (arXiv:2610.19232) | Per-layer utilization should not be identical across layers | Supports our per-layer view: global metrics hide inter-layer differences |
| [135] *Expert Coupling in MoE Pretraining* (arXiv:2610.09372) | At EP32 + top-2, collectives take 45% of a step; routing is already correlated early in pretraining | Early routing state has lasting consequences, matching our "locked at step 40" |
| [136] *MoE Pretraining: Parallelism Layout Changes the Model, Not Quality* (arXiv:2611.15271) | Changing the parallelism layout changes the model but not quality | Detailed in §6.1 |
| [137] *TopoEP: Topology-Aware Load Balancing* (arXiv:2609.35481) | Dynamic routing causes severe imbalance at scale; GPUs hosting hot experts become stragglers | Engineering motivation for caring about this metric |
| [138] *GaP-MoE: Explicit Expert Specialization via Orthogonal Gradient Accumulation* (arXiv:2610.29355) | Router-based methods remain prone to routing collapse; proposes **gradient accumulation with orthogonal projection** (projection is the mechanism, accumulation the scaffolding) | Agrees that collapse is a real failure mode |
| [139] *Zepp: Accelerating Distributed MoE Serving under Relaxed Balance Constraints* (arXiv:2610.11158) | Treats balance as a constraint rather than an objective; the operations added for balance can themselves be costly | Same direction as "more balance is not always better" |
| [140] *PMR: MoE Routing with Shared Prototypes and Congestion Pricing* (arXiv:2611.19413) | Models input matching and expert allocation separately | A structural approach — exactly what §0.4 suggests |
| [141] *Communicate the Change: Efficient Expert Parallelism via Activation Compression* (arXiv:2611.22215) | EP collectives are the scaling bottleneck | Engineering motivation |
| [142] *HobbyLM: A Sparse MoE Model Family on a Hobby Budget* (arXiv:2610.34582) | Small-budget MoE with single-variable ablations, sigmoid routing + aux-loss-free balancing | Closest experimental setting to ours; directly comparable |
| [143] *Scale, Timing, and Structure Outside the Experts: Auditing Expert Specialisation in a Financial MoE* (arXiv:2612.08821) | Audits four probes for "expert specialisation" and finds every reported signal is removed by a targeted control, falls below a pre-fixed negligibility threshold, or does not depend on the routed experts; also **plants specialisations of known size to bound probe sensitivity** | **Closest in spirit**: also auditing a widely believed measure. They additionally bound what the probe could miss — we do not |
| [144] *Learning Token-Population Geometry for Sparse Mixture-of-Experts* (arXiv:2612.07026) | "Load balancing regulates expert traffic, not how assigned representations are organized"; uses selection-only bias to regulate utilization separately | Same direction, and it uses exactly the bias form we measure |

**⇒ If you only read two**: [133] (over-balancing destroys the signal) and [131] (balance as feedback control). The first is closest to our claim; the second gives our result a more general frame.
**⇒ If you care about method**: [143] — it does the step we did not (planting a known effect to bound probe sensitivity).

> **Note**: the one-line summaries above are taken from titles and abstracts; **we did not reproduce their experiments**. Where a summary disagrees with the paper, the paper wins.

---
### 6.2c An external data point: no expert collapse at 4 experts, but strong combination concentration (received 2026-12-09)

> These figures were provided by Donghyun Jeong (University of Seoul) after we wrote to him.
> **They constrain our claim rather than support it.**
>
> Quoted with the author's permission (`please feel free to cite the results I shared`). The CVs below were recomputed by the author with the **sample** standard deviation to match our convention.
> The author describes these as existing records from an "earlier model version"; **we have not verified whether they already appear in his paper**, so treat the original wording as authoritative.

**Their setup**: 6 layers / 4 experts per layer / top_k=2 / trained from scratch / single seed / ~42,000 steps.
Layers 1, 3 and 5 were recorded, 10,240 tokens each. **A load-balancing auxiliary loss was enabled.**

**Per-layer active experts and global cv**:

| Model | Mean active experts | Aggregated load [E0,E1,E2,E3] | Global cv |
|---|---|---|---|
| SMoE (baseline) | **4.00 / 4** | [15127, 16000, 15212, 15101] | 0.0280 |
| GaP-MoE, γ=−1 | **4.00 / 4** | [15333, 15866, 15022, 15219] | 0.0235 |
| GaP-MoE, γ=0.7 | **4.00 / 4** | [15470, 16021, 15071, 14878] | 0.0329 |

**But combination preference is strong** (share of the two most frequent top-2 combinations per layer):

| Layer | Most frequent combinations | SMoE | γ=−1 | γ=0.7 |
|---|---|---|---|---|
| 1 | (0,1), (2,3) | **85.4%** | 85.8% | 83.1% |
| 3 | (0,2), (1,3) | 47.2% | 48.0% | 46.4% |
| 5 | (0,1), (2,3) | 48.5% | 47.9% | 46.8% |

### What this means for our claim

**1. Our collapse finding has a scope, and it has to be stated.**

The 2.11 / 8 we report (25 layers using exactly two experts) is an **8-expert, top_k=2, no-aux**
phenomenon. At 4 experts with an aux term, the same diagnostic returns **4.00 / 4** — no expert-level
collapse at all.

**⇒ The correct phrasing is**: coverage collapse appears in the "few experts + no auxiliary loss"
regime; add an aux term and the same diagnostic sees a fully open layer.
**⇒ This agrees with §0 rather than contradicting it**: aux is a token-dependent gradient, which is
exactly the class of intervention that can keep coverage open.

**2. But "no collapse" is not "no structure".**

Layer 1 puts **85%** of its tokens into two of the six possible combinations, while global cv reads
**0.028** — **the most extreme low-cv / high-concentration example we have, more extreme than our own**.

**⇒ It moves "cv and structural concentration are two axes" from our 0.27-vs-0.46 comparison onto a
cleaner case: at cv 0.028, 85% of routing in a layer has already converged to two combinations.**

**3. Their metric is finer than ours.**

We counted *how many distinct combinations* (`unique_combos`); they measured *what share the top few
combinations take*. **The latter sees something the former cannot**: all 24 combinations can be in use
(`unique_combos` = 24) while one combination still holds 85%.

**⇒ A future revision should add the combination-share dimension.**

**4. Convention difference (if you reuse these figures)**

The author's original figures used the **population** standard deviation (0.0242 / 0.0204 / 0.0285);
this document uses the **sample** one (n−1). The table above has been recomputed on the latter
(0.0280 / 0.0235 / 0.0329) and supplied by the author. The two conventions differ by 15–16% here,
which is not negligible at E=4 — comparisons across documents must use one or the other.

---

### 6.2d A fully open case under the same configuration (received 2026-12-10)

> Data provided by Wending Wang (Sichuan University, the PMR paper) by email, quoted with permission.

**Same configuration family, two outcomes:**

| Source | Layers | Experts/layer | Routing | Active experts | Share range |
|---|---|---|---|---|---|
| This document §0.3 | 28 | 8 | top-2 | **2.11 / 8** | — |
| Their PMR-V2 | 16 | 8 | top-2 | **8.00 / 8** | 9.06% – 16.41% (even reference 12.50%) |
| Their PMR-V3 | 16 | 4 | top-2 | **4.00 / 4** | 19.24% – 30.15% (even reference 25.00%) |

**⇒ What this row rules out:**

Our 2.11 / 8 is **not** the fate of "8 experts + top-2". The same setup can run fully open at 8/8.
The correct statement is that collapse appeared under **our training conditions** (no auxiliary loss,
single card, 260 steps), not that the configuration causes it.

**⇒ This answers §0.4 directly: coverage is a training-conditions question, not a configuration one.**

They also offered a mechanism upstream of our proof: the router loses the ability to discriminate
between tokens, plausibly because in a low-dimensional space the angles of a regular simplex spanned
by K prototypes approach 90° as K grows. **We proved "identical ordering ⇒ additive bias cannot help";
we did not explain "why orderings become identical". This is a candidate explanation.**

---
### 6.3 Claims We Did **Not** Adopt

This document does **not** claim that "some universal intervention strength exists". See the caveats in Section 5.

---

## 7. Reproduction Conditions (Three, All Mandatory)

1. **The same ckpt file** (not "the same seed")
2. **The same window length** (not "roughly the same")
3. **The intervention magnitude is computed on the fly from the current baseline's own load** (not reused from another baseline's value)

> We distilled these three after stepping in the pits ourselves. Omit them and reproduction will fail.

---

## 8. Limitations

| Item | Note |
|---|---|
| Scale | 1.2B / 8 experts / top_k=2 |
| **Method-version coverage** | We measure the **pure** aux-loss-free **variant** of the V3 era. From V4 on it became "aux-loss-free + a small amount of sequence-wise balance loss" (arXiv:2606.19348), and V4.1 further splits the bias per modality (arXiv:2609.19969) — **neither of these two variants was measured** |
| Data | A single corpus (56.35 M tokens; the original record reads 5635 in units of 10⁴); the long-training run actually consumed **53.54 M tokens** (original record 5354 in units of 10⁴, the two sessions added together) |
| Model extrapolation | **larger models / more experts not verified** |
| L1 of a ckpt switch | two observations, each **N=1**: 0.2493 (same day, **two different 130-step baselines**, each continued, windows 130 vs 128 steps) and 0.5638 (two independent trainings)<br>**Two observations are not enough for a "typical cross-run value"** |
| L1 of a seed switch | **5 seeds, 10 pairs (0.2752~0.4736)** — the largest sample in this document on "cross-run differences" (see note ⑥) |
| **Repeats on the same base** | **Done once, within a single instance**: group A of §2.1 is one ckpt copied into two arms (`A1` / `A2`, `L1 = 0.0005`).<br>**What was not done is a cross-instance repeat of the same base** — rerunning the same configuration on another machine or session.<br>Reason: the ckpt that produced `0.1077` was destroyed with the instance. **This is an inherent cost of the "ckpts are not persisted" experimental design**, not an oversight |
| Mechanism of the optimum | **undetermined** (**partly ruled out**: 0.79 vs 0.71, not fully attributed) |
| Comparability of SNR | Baidu noise 0 / Ascend 1e-4~6e-4, **not comparable across platforms** |

---

## 9. About This Material Itself

### 9.1 AI Collaboration

The code, experiment execution, analysis and writing in this repository were produced with the assistance of AI systems; humans were responsible for direction-setting and final review.
**The full account (including a record of the AI being proven wrong more than 10 times during this work) is in [AI-COLLABORATION.md](AI-COLLABORATION.md).**

> We chose to publish the AI's mistakes because **a narrative that never errs is more suspect than a process that errs and then checks itself.**

### 9.2 Reference Verification

The top of `REFERENCES.md` states the **scope of verification**: the titles and identifiers of all eight references were checked;
for the five cited in the body (**[1]–[5]**, with [3] cited in §6.0 as the source of the method), the wording of their conclusions
was compared against their abstracts;
the three background references had only their identifiers and titles checked, and their conclusions are not used in the body.
**Note**: the technical details of [4] V4 and [5] V4.1-Flash (sequence-wise balance loss, Sigmoid→Sqrt(Softplus)) are cited from their abstracts and have not been independently verified.

### 9.3 Corrections Welcome

This repository is **a work in progress, and we do not rule out that undiscovered errors remain**.
If you find a problem, please open an issue — that is better than letting the error spread.

## 10. If You Remember Only One Sentence

> **Do not judge routing by cv alone** — it tells you how evenly the shares are split, not how many experts are working.
> What we measured: at a global cv of 0.22, only 2.1 out of 8 experts per layer were receiving any tokens.
>
> **And aux-loss-free additive bias cannot fix that** — it gives each expert a constant, identical for every token,
> so it does not change the ordering between tokens: a collapsed layer keeps its 2 experts.
> A larger step does not help (not even 10×) and going per-layer does not help either — the dividing line is whether the intervention depends on token identity.
>
> Incidentally: cross-run spread (switching the seed, L1 median 0.3620) is more than 3× the intervention effect (0.1077)
> you want to measure, and after about 60~80 steps the distribution stops moving — so neither "train longer" nor "try another seed"
> rescues a single comparison. (The one exception is the very same ckpt file: there the noise is on the order of 1e-4.)
