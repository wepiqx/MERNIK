# GNOM — learned damage allocator (Gnom-0.2 home)

Gnom predicts measured quantization damage per tied group from cheap
static features, so the queue can spend megabytes where a *learned*
model says it matters — not where a hand formula guesses.

## Layout

```
gnom/
  README.md            this file
  labels/              teacher labels (damage sweeps), one file per run:
    spark17_damage_q4.jsonl   Spark-1.7B, Q5_K base → Q4_K drops (112+BASE)
    spark17_damage_q3.jsonl   Spark-1.7B, Q5_K base → Q3_K drops (112+BASE)
    damage_4b.jsonl           Spark-4B, Q5_K base → Q4_K drops (66+BASE)
    damage_v3_q5q2.jsonl      MiniCPM5-2B, Q5_K base → Q2_K drops (168+BASE)
    damage_minicpm.jsonl      MiniCPM5-2B, second run (168+BASE)
    damage_kaggle.jsonl       tiny probe set (7, held out / skipped)
    damage_4b_kld[_q3,_q2].jsonl   4B KLD, paired 3-tier × 19 (19+BASE each)
    damage_17_kld.jsonl       1.7B KLD Q3 × 112 (wiki)
    damage_17_q2_kld.jsonl    1.7B KLD Q2 × 112 (THE TAIL: mean 15× Q3)
    damage_4b_rlmini.jsonl    4B PPL-damage on rl_reasoning_mini (144+BASE)
    damage_m2_rlmini.jsonl    M2 RL-mini, partial (M2 path parked on RAM)
    damage_17_rlmini.jsonl    1.7B RL-mini + new KLD columns (chained, queued behind disk guard)
  features/            per-model feature matrices (built, deterministic):
    <model>.npz         X per tensor (15-dim, raw) + names + model stats
  models/              trained nets (.npz) + netpred.json for duels
  build_features.py    imatrix + weights → features (one model at a time)
  train_gnom.py        pool → variants → report (random + leave-one-model-out)
```

Label line format: `{"unit": "<type>@<layer>[+...]", "tensors": [...],
"ppl": float, "damage": float}` plus one `{"unit": "BASELINE", "ppl": f}`.
Damage is stored absolute; training divides by base PPL (relative).
Tier bpws in pool.json: base 5.5 (Q5_K) everywhere; drops 4.5 (Q4_K),
3.44 (Q3_K), 2.5 (v3 Q2-class, exact sub-tier unverified — curve
feature approximate, flagged).

## Features (15-dim, `tinynet.featurize`)

6 type one-hot (attn_gate, attn_qkv, attn_output, ffn_gate, ffn_up,
ffn_down) + layer_pos + log10(n_elements) + timp_mean + timp_max +
ssim_fragility + energy_concentration + 3 weight stats
(log10(std), clipped kurtosis, log10(max/mean)).

Scale-invariance (the −99 detonation lesson) is applied at TRAIN time,
per model: timp as in-model z-score, logN vs model median. Raw values
stay in the .npz; standardization lives in the trainer.

## Models (variants, same param budget ~300)

- **trunk-only** — shared MLP, all labels pooled.
- **trunk+model-bias** — mixed-effects lifted groups→models (James-Stein).
- **moe-shared** — 1 shared + 6 routed experts (`tinynet`, Flash-Next mirror).
- **timp-baseline** — must-beat reference (raw timp_sum rank).

## Exams

- **random-split Spearman** — continuity with Gnom-0.1 (old best 0.309).
- **leave-one-model-out Spearman** — THE exam: train on 2 models, test
  on the 3rd unseen (emulates zero-shot to 9B). Groups never leak.
- **Duel bar: LOMO ≥ 0.45.** Below it we don't duel (0.3 lost already:
  netdmg 70.94). Above it: `netpred.json` → `--utility netdmg` on
  Spark-4B → PPL smoke + HE verdict vs SMAPE/MSE.

## Results (Gnom-0.2, 2026-09-26, n=626 pooled)

| Variant | random-split | LOMO (minicpm/spark17/spark4b) |
|:--------|------------:|:-------------------------------|
| trunk | 0.170 | −0.056 (−0.28/−0.09/+0.20) |
| trunk+model-bias | 0.226 | **+0.060** (0.14/0.06/−0.02) |
| moe-shared | 0.228 | −0.099 |
| timp_sum baseline | 0.195 | — |

**FAIL (bar 0.45).** Mapping verified 626/626 — no plumbing bug.
Label scales explain it: spark17-q4 std 0.77 vs noise floor ~1.0,
minicpm std 0.024–0.057 (microscopic). PPL-damage at these drop sizes
is mostly noise + model-specific physics; no static feature set ranks
it across models. Narrowed finding (mailbox 2026-09-28, SMALL verified):
per-group PPL damage at one small drop (q4: std 0.7726 BELOW the ~1.0
noise floor) was unmeasurable, and static features ranked it near zero
ACROSS models (LOMO ≤ 0.06). Within-model heldout stays positive
(0.17–0.23) — and Gnom was always a modulator ON TOP of imatrix
importance, never a replacement, so "does not TRANSFER between models",
not "damage is not importance". Next: KLD-damage
labels (`--kld-base` already in the sweep; Soulfate gone, run our own
KLD battery) — same pipeline, `damage_kld` key, no rework.

## SSIM-damage (third metric, 2026-09-26)

`ssim_damage.py`: per-group (1−SSIM) at drop tier, fake-quant, CPU-only
(112 labels in ~3 min, no GPU). Key finding: rank-corr(SSIM-dmg,
PPL-dmg) = **0.041** — orthogonal views; structure ≠ sharpness.
Learnability (1.7B, random split): trunk **0.978**, timp 0.626.
Caveat: SSIM derives from the weights, so high score partly inverts
the computation — value is as a cheap SURROGATE (instant estimate vs
minutes of fake-quant), not as discovery. The decider: which rank
predicts KLD-damage / HE when those land.

Perceptual SSIM (`--perceptual`: column damage weighted by imatrix
input energy): rank-corr with plain SSIM 0.784, with PPL 0.001.
Refines within the structural view (stretches the tail 0.026 vs
0.0088) but doesn't bridge to PPL — improvement, not breakthrough.
MS-SSIM (`--ms`: geometric blend over block sizes 64/256/1024):
rank-corr with plain SSIM **0.998** — scales agree, zero new info.
Killed in 5 minutes, scar kept: on weights, coarse drift and fine
texture rank identically.
GMSD (`--gmsd`: gradient-magnitude similarity pooled by STD — weakest
link dominates): rank-corr with SSIM **0.991**, with PPL 0.036. Dead
too: deviation pooling doesn't reorder vs mean pooling. Scoreboard
4/4: all structural metrics rank together, all orthogonal to PPL.

## KLD-damage (first labels, 2026-09-27)

112 labels (1.7B Q5→Q4, two-pass run_ppl fix). Arbitration:
rank-corr(KLD,PPL) = **0.018**, rank-corr(KLD,SSIM) = 0.142 — KLD walks
its own samurai path, orthogonal to both. Three mutually blind views.
Learnability (random split, full set): modelbias **0.609** vs timp 0.104
— KLD signal an order more learnable than PPL ever was (0.23 max).
Caveat: single model, no LOMO yet. Awaiting forge Q3-KLD (curve) +
4B-KLD (LOMO).

## KLD multitier + tail (pool v2/v3, 2026-10-03)

- Pool v2: 4B Q4/Q3/Q2 × 19 + 1.7B Q3/Q2 × 112 (n=281, `damage_kld`).
  **moeshared LOMO=0.464 vs bar 0.45 — PASS** (first pass on record).
  What moved it: the 1.7B-Q2 tail (KLD mean 15× Q3, max 0.45; 56/112
  units are tail events, attn-tissue dominated). Transfer failed while
  the pool had no tail.
- Pool v3 (+ M2 RL-mini PPL labels, n=333): corr **trunk LOMO=0.484 —
  PASS**; rank 0.591 vs 0.60 — miss by 0.009 (M2-PPL rows cost ranking
  transfer; mixing metrics isn't free).
- Multitier finding: paired within-unit × across-tier labels are the
  design that finally has power. Single-tier pools never cleared 0.1.

## Rank loss, RDO, tree (2026-10-03/04)

- **RankNet** (`train_rank`, within-model pairs, pair-accuracy, coin
  0.50, bar 0.60): 0.575 → 0.703 (pool v2) → 0.591 (pool v3). Decisions
  transfer better than values, everywhere.
- **RDO weighting tried and lost**: raw gap-weights 0.563, Huber
  sandwich (dead-zone + cap) 0.568, uniform 0.575. On n≈770 noisy
  labels the boundary lives in close pairs; giants mislead. Uniform
  stands; the saga is commented in the code.
- **CART allocator** (`tree_alloc.py`, operator's idea): readable
  IF-rules, heldout 0.611, LOMO 0.184 (beats trunk 0.025, loses to
  moeshared). Right shape, same transfer wall.
- **Cold-start note:** timp_mean correlates 0.68 with tensor class —
  imatrix energy is largely predictable from statics. The wall is the
  mapping (features→damage), not the features.

## Multitask trunk (2026-10-04, operator's logic — then a retraction)

Hiring a tutor for all subjects to learn one is waste. `train_multi.py`:
one shared trunk, several heads, per-metric standardization.

RETRACTED 2026-10-04 (same day): the first 3-head run (0.688/0.684/
0.690, all PASS) was VOID — pool specs carry a per-file `"metric"`
override, so every head silently loaded `damage_kld`: one metric
thrice (hence the suspiciously identical trio). Fixed by
`force_metric=True` + gtag-alignment check. Honest head set on
mixed pools: only keys present in ALL files (`damage_kld`,
`damage`). Re-running; numbers below when they land.

The wall was DATA, not architecture. Every failed transfer in this
project ran on thin pools; the moment the pool held tail labels
(1.7B-Q2) and multiple views, both regression (0.464) and decisions
(0.703) crossed the bar. Feed the tutor everything, learn everything.

## netdmg duel (2026-10-04, loop closed)

- `riniqm2netdmg` (SMSE-base × pool-v3 trunk modulator, M2+qwen38
  @5100): PPL 7.5944, HE **150/164**, HE+ 142/164. Duel vs Q38 (151):
  **0/3, NOISE** — tie, stated as tie. Labels → bar → listening
  modulator → build → battery → tie with the king, end to end.
- Note: the modulator consumed v3 TRUNK (corr PASS), not rank. The
  consumer (`experimental.py`) z-scores predictions properly (earlier
  "switch" worry retracted after re-reading).

## New KLD columns (2026-10-04, free)

- The KLD pass always printed more than Mean KLD; the sweep now parses
  `kld_max` (tail/detonation), `kld_median` (skew), `dp_rms`
  (behavioral shift), `same_top` (top-1 agreement). Same run, zero
  extra compute. Trainer reads them by `--metric` key, no plumbing.
- Direction note: ours is teacher→student KL (the weaker direction
  per 2026 lit); flipping needs a binary patch (parked). SSIM stays
  dead — all variants measured, none revived.

## Why not finetune Laya

Laya is a 322M classifier in its own framework (GPU training, чужой
стек) for decision tasks. Gnom is 150–300 params of numpy on CPU,
trained in minutes, predicting a number the queue consumes directly.
Right tool, right size. (Laya honest-culture fans though — ECE scars.)

## KLD-only rewrite + BF16 bug (2026-10-16)

`train_gnom.py` rewritten: PPL/SSIM paths are dead (archival only),
5 KLD-family targets (`damage_kld`, `_max`, `_median`, `dp_rms`,
`same_top`), null-safe multi-column loader, strict mapping hard-stop
(`mapping: U/U, T/T`, exits 1 on any miss), NaN-masked 2D targets,
MDE/power next to every verdict (`--target-z`, `--tail-feats`,
`--no-w-center` below). Verified to reproduce the historic
baseline on unmodified code (pool_v2: moeshared LOMO **0.464**,
rank LOMO-acc **0.703** — exact).

**The BF16 bug (caught by the plumbing check).** `build_features.py`
read BF16 model weights as bytes (`np.array(t.data, float32)` on a
uint8 byte-view): 4 garbage weight-stat columns on every BF16 feature
set (uniform-bytes signature: log10std ≈ 1.84, i.e. std ≈ 70 for
weights), and the 18 GB Ornith build OOMed on the float64 upcast
(9.7 GB anon RSS). spark17 was unaffected (its npz came from an
F16-decodable file — rebuild diff 2e-10). spark4b/minicpm/m2q38
all carried the garbage. Fix: byte-view BF16 through
`ml_dtypes.bfloat16`, weight stats computed in chunked streaming
passes (bounded RAM, same formulas).

Rebuilt features: spark4b (216), spark17 (168), minicpm (294, needs
`--ssim-table models/ssim_minicpm.npz` to match the old frag column),
Ornith (249, NEW). Columns 0–11 verified identical to the old files
(minicpm needed the ssim table; spark17 exact without).
**m2q38 caveat (flagged, not fixed):** the old npz was built with
the M2-native qwen38 lens imatrix (`RINIQ-M2-qwen38.imatrix.gguf`,
Sep 17), which no longer exists on disk — a rebuild with the MiMo
imatrix matches 248/248 names but shifts every imatrix column
(timp_mean ratio 0.93–1.39 per tensor). The old npz is restored
unchanged; m2q38 rows don't enter pools v2/v4, so nothing current
is affected. Regenerating the lens needs `llama-imatrix` on an M2
build with `Qwen3.8-27B-calibration-v6.txt` (both exist).

**Correction to the 0.464 story.** The historic PASS partly rode the
bug: with byte-garbage stats the spark4b weight columns were
near-constant blobs (accidentally scale-free across models).
Correct stats + raw columns: pool_v2 moeshared LOMO **0.225**
(honest FAIL). The principled fix is `--w-center` (DEFAULT ON):
weight-stat columns centered on each model's own median — the
"z-score per model later" the raw features were always designed for.
(`--no-w-center` restores raw for archaeology.)

Final verdicts, fixed features + w-center (report always
random+LOMO+timp-baseline; bars 0.45 LOMO / 0.60 rank; MDE in logs):

| pool | best regression | rank LOMO-acc |
|:-----|:---------------:|:-------------:|
| v2 raw (n=281) | modelbias 0.491 PASS / moeshared 0.382 | 0.621 PASS |
| v2 `--target-z` | moeshared **0.537 PASS** (trunk 0.488, modelbias 0.445) | 0.621 PASS |
| v4 raw (n=393 = v2 + 1.7B-RL KLD) | moeshared 0.318 FAIL | 0.636 PASS |
| v4 `--target-z` | moeshared **0.575 PASS** (modelbias 0.546, trunk 0.433) | 0.636 PASS |
| v4 `--tail-feats` | moeshared 0.318 (interactions move nothing) | **0.672 PASS** |

Two levers hold across pools: (1) `--target-z` (z-score the target
within each pool row/file — the exam is per-fold Spearman,
scale-invariant, so removing cross-corpus scale nuisance only helps
the training; v4 moeshared 0.318→0.575). (2) `--tail-feats`
(d×{timp_mean,timp_max,econc,attn}): +0.03–0.05 rank-LOMO on v4,
nothing on regression — the tail helps decisions, not values.
Multi-target (`train_multi.py`, 5 heads, NaN-masked): coverage
kld 393/393, tail columns 112/393; random kld 0.768 / median 0.699 /
dp_rms 0.667 / same_top 0.659 / max 0.115 (n=26); LOMO kld 0.323
FAIL, tail heads n/a (labels live on one file only — evaluable when
a second 5-column file lands).
timp baselines stay flat everywhere (raw ≤0.08, LOMO ≈0.0/−0.17),
so nothing here is timp wearing a hat.

Pool v4 (`gnom/pool_v4.json`, n=393): v2 rows + `damage_17_rlmini`
(1.7B-RL KLD, 112 units, all 5 columns). Ornith row reserved:
features `gnom/features/ornith.npz` built and ready; labels land on
forge, don't touch the live file.

## Curriculum probes (2026-10-17, negative — all recorded)

- **Width:** 16-8 vs 8-4 (`--hidden`): trunk LOMO 0.418→0.557 under
  `--target-z`, rank 0.669; moeshared holds 0.575 at fixed width.
  Capacity helps transfer; does not clear the moeshared bar.
- **Unit identity (`--namefeats hash/anon/layerabs`, +16 columns):**
  memorizes within model (random up, rank up to 0.696) but does NOT
  transfer cross-model — LOMO stays 0.248–0.287, and modelbias LOMO
  drops (0.491→0.383 on v2). anon ≈ hash ≈ layerabs (unit order is
  positional, so anon is not anonymous). Conclusion: identity features
  are poison for the transitive exam; keep `--namefeats off`.
- **Lens-free (`--mask-timp`):** removes imatrix columns; trunk LOMO
  0.433→0.388 on v4-tz. The lens carries real signal; no lens, no
  transfer.
- **netdmg (lens-ful, zero-shot):** BATTLEFIELD duel at 3000 (spark)
  and 4000 (ornith) — 0/3 both times. Below Q4 it replicates the
  SMAPE shape (IQ2-mass + Q8-peaks) and loses on PPL. Quarantined.
- **netpure (lens-only, no MSE base):** even worse — 3/3 against
  SMSE at 4000 (HE 44 vs 77, HE+ 40 vs 70, empties 90 vs 70,
  PPL 11.72 vs 10.65). Quarantined.
- **netdmg vs SMAPE:** byte-identical allocation when netdmg's
  table is unmodulated — the base gain IS SMAPE. Any multiplier
  inherits the shape of death. **Meta-lesson: the next modulator must
  REPLACE the base, not multiply it.**


## Strict leave-one-MODEL-out exam (2026-10-17, negative)

The default `--units` exam is leave-one-FILE-out, and files of the same
model share unit tags (ffn_down@5 in the q3 file and the q2 file name the
same layer). `--namefeats` (0.696 rank LOMO) proved the trunk can
memorize that identity and pass on it. The honest exam drops EVERY row of
the held-out model:

| exam | pool_v4 (n=393) | pool_v2 (n=281) |
|:-----|:---------------:|:---------------:|
| trunk LOMO (strict) | 0.259 FAIL | 0.123 FAIL |
| moeshared LOMO (strict) | 0.261 FAIL | 0.284 FAIL |
| rank LOMO-acc (strict) | 0.540 FAIL | 0.517 FAIL |

Bars 0.45 / 0.60 are reachable only on the within-model exam. There is
NO cross-model transfer in this feature set: Gnom learns per-model
physics and the tags mask it as transfer. Within-model modulation
still works (0.575) and is what the queue consumes — but the "zero-shot
to 9B" claim is void until a second model family enters the pool
(Ornith labels are the door).

## Multiseed stability (2026-10-17, CPU, 3 seeds)

Trunk LOMO on pool_v4 `--target-z`: seed 7 = 0.433, seed 1 = 0.412,
seed 42 = 0.441. Spread 0.029 — inside the MDE (~0.217 on the mean,
~0.46 on a single fold). The 0.557 from the 16-8 width is one seed
and not replicated; treat as suggestive only. modelbias is the noisy
one (0.407–0.546 across widths) — not used for decisions.

## Skewness feature (2026-10-18, REMOVED — verdict: destabilizing)

Tried as the 17th weight-stat column (third central moment / std^3,
clip(-20,20)/10), computed in bounded RAM like the other four.
All four .npz rebuilt (17 cols), pools retrained:

| config | 16 cols | 17 cols (skew) |
|:-------|:-------:|:--------------:|
| v2 raw moeshared LOMO | 0.537 | 0.383 (−0.154) |
| v2 tz best variant | 0.537 moeshared | 0.618 trunk (variant switch) |
| v2 rank LOMO-acc | 0.621 | 0.593 |
| v4 tz moeshared LOMO | 0.575 | 0.575 (exact) |
| v4 tz rank | 0.636 | 0.627 |
| v4 tail rank | 0.672 | 0.662 |

v4 is untouched (0.575 byte-identical), but v2 goes actively negative
and the BEST VARIANT SWITCHES under noise — that is destabilizing the
config choice, not a neutral column. Removed same day; features rebuilt
to 16 cols; v2-tz reproduces 0.537/0.621 exactly.

## imatrix min/sum columns (2026-10-20, TRIAL — unstable at small n)

The unconsumed imatrix tails (importance_min, importance_sum) added as
columns 16-17 (log10-compressed). No teacher needed — pure imatrix.
Paired A/B on clean rl17_q4 (n=112, 5-fold, same folds/seeds):

| seed | 18 cols (with) | 16 cols (without) | delta |
|:-----|:--------------:|:-----------------:|:-----:|
| 7    | 0.649          | 0.560             | +0.089 |
| 11   | 0.638          | 0.668             | -0.030 |
| 42   | 0.464          | 0.697             | -0.233 |
| mean | 0.584          | 0.642             | -0.060 |

Direction FLIPS across seeds; paired mean -0.060 over 15 folds. The
columns add variance without reliable gain at n=112 (200 params on ~89
train units). NOT a feature verdict — a data-size verdict. Code kept
(ON); re-test when the forge pool lands (hundreds of units). Note:
imatrix_divergence (spread across 2+ lenses) is NOT implemented — 1.7B
has one lens only, and the second would need GPU time the teacher owns.

## Gnom netpure vs SMSE — Spark-X2.6-4B @2250 (2026-10-22, PPL stage)

Clean-pool trunk (512 units, 2 models x 2 tiers, rlmini, KLD-only) trained
on spark17+spark4b; netpred applied to X2.6 zero-shot. Lens transfer
verified: imatrix Spearman(2.5, 2.6) = 0.9964, top-50 overlap 50/50.

| arm | weight | PPL (wiki, ctx1024) |
|:----|-------:|--------------------:|
| stock Q4_K_M (XHToken) | 2475 MiB | 20.6148 |
| MERNIK-2250-SMSE | 2250 MiB | 19.2660 |
| MERNIK-2250-Gnom/netpure | 2250 MiB | **18.3646** |

The two MERNIK arms differ in SIX tensors (290) at identical weight:
SMSE protects blk.27.attn_gate/qkv + blk.35.attn_output; netpure
protects blk.0.attn_gate/qkv + blk.11.attn_output.

Why the canary is trustworthy HERE (it is not in general): the early-layer
law is independently validated. True damage mass in layers 0-5 / >=24:
1.7B-Q4 43.2%/3.2%, 4B-Q4 36.4%/7.4% — and Gnom's zero-shot prediction
on Ornith 1.5 (never seen) gives 48.3%/6.4%. Same law, third model.
PPL and the law agree, which is stronger than PPL alone — but PPL still
does not certify: the HE column decides (SMAPE precedent: PPL fine, HE
-41). HE battery for the netpure arm is the arbiter.

### The law, decomposed (2026-10-22, PPL over 302 wiki chunks)

| arm | PPL (wiki, ctx1024) | Q5 tensors (excl. token_embd) |
|:----|--------------------:|:-------------------------------|
| stock Q4_K_M (2475 MiB) | 20.6148 +/- 0.179 | — (Q6-heavy) |
| MERNIK-2250-SMSE | 19.2660 +/- 0.164 | blk.27.attn_gate/qkv, blk.35.attn_output |
| MERNIK-2250-LAWONLY (depth prior) | 18.6080 +/- 0.157 | blk.7.attn_gate/qkv, blk.11.attn_output |
| MERNIK-2250-Gnom/netpure | **18.3646 +/- 0.155** | blk.0.attn_gate/qkv, blk.11.attn_output |

All three MERNIK arms weigh 2254.8 MiB and differ in THREE tensors.

Win decomposition: the depth prior alone buys -0.66 PPL over SMSE; Gnom
adds -0.24 MORE on top of it. Mechanism: layer 0 is an OUTLIER, not
merely "early" — true damage in layer 0 vs mean(layers 1-3): 2.3x (1.7B
Q4), 1.6x (1.7B Q3), 4.6x (4B Q4), 3.3x (4B Q3). A monotone depth prior
cannot express that (it promotes layer 1-2); Gnom promotes layer 0, and
the PPL follows. Gnom's unique contribution is the NON-monotone part.

Caveats: PPL is the canary, not the certificate (SMAPE precedent: PPL
fine, HE -41). Gnom's per-tier skill is asymmetric: rho 0.80 on the Q3
legs vs 0.29-0.40 on the Q4 legs — Gnom is a low-bit-regime instrument.
The "cross-model 0.801" headline is Q3-driven; the honest Q4-regime
number is 0.29-0.40.
