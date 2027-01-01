# Research notes

Condensed measured findings from the original long README. Full chronological scars remain in [DIARY](../DIARY.md); specialized lab notes are linked in [README](../README.md). Historical numbers are not rewritten after learning an instrument was wrong; corrections say what changed.

## Current defaults

- `--size 6800`, `--utility mse`, `--pin-small 5`, bottom-up; `gnom` needs `--netpred`; `--top-down` optional.
- `--pin-small` protects small control-plane tensors cheaply; trade is size, not guaranteed quality. Dry-run because many small tensors can add up. `pin-small=1` / `5` no-op on Nanbeige4.3-3B at `size=2500`; `pin-small=10` starts pinning `attn_k`,`attn_v`, needs `size>2500`. Other models differ; verify actual generated diff.
- `FORCE_F32_TYPES`, output, embeddings, routers, MTP, F32, F16, Q4/Q5/Q6/Q8, F16 pinning details are in [Architecture](architecture.md).

## Measured laws

### L0 — Sub-4 law

Any tier below Q4 hurts; fewer is better. Sub-4 exposure at ~4 GB is lava across tested families. Limiting sub-4 exposure rescues builds. `TOXICITY_SUB4=2.0`. Below Q4, physics dominates; inside Q4+, utilities often fight inside verdict noise. Floor-first examples include Mellum floor ~7428 MiB; smaller budgets need sub-Q4 or fail.

### L1 — Budget law

`SMSE` is simple + robust: it blends SMAPE-relative + MSE-absolute scoring and is better than plain `SMAPE` + `MSE` on almost every budget, especially low-budget / sub-Q4. `Gnom` can outperform `SMSE` when a matching per-group damage table is available. Above Q4, allocations often tie on capability; fidelity-per-megabyte wins. Results remain model/family dependent; no crown inside noise. Historical per-family notes may contain older contradictory runs.

### L2 — Depth law: early blocks carry damage

Across tested models, early blocks have disproportionate measured damage. Gemma manual SHQ6; Spark-X2.5-1.7B; Spark-X2.5-4B; Ornith-1.5-9B all show early-layer concentration. Layers 0–5 often ~36–57%, later ~3–9%; Ornith blocks 0,1,2,3,11 hot; hot band ~7.4×. Errors born early are amplified through depth; activation magnitude grows while imatrix pressure tends to late layers. Exact hot block is architecture-specific.

### L3 — Which block is learned ranker value

Layer 0 vs layers 1–3 spike varies by architecture. Monotone depth prior can't express early spike; learned ranker chooses which early tensor. Spark-X2.6-4B comparison: Gnom 18.3646 vs LAWONLY 18.6080 vs SMSE 19.2660 vs stock Q4 20.6148 PPL at 2254.8 MiB. Gnom picks `blk.0`; hand law picks `blk.7`; SMSE picks later blocks; KLD mechanism checked. Gnom per-tier skill asymmetric; Q4-regime honest numbers ~0.29–0.40 vs Q3-driven higher transfer.

### L4 — F32 / F16 / norms shield

Rank-1 tensors, norms, biases, `ssm_conv1d`, `mhc_attn`, `mhc_ffn`, `ssm_alpha`, `ssm_beta`, etc. are F32 or otherwise fixed outside budget where llama.cpp won't honor quantization. `--pin-norms` removed no-op. Old "norms shield" improvements are **budget redirect**, not precision protection; don't say norms were requantized. `legacy_1d` reproduction doesn't change llama.cpp F32 output.

### L5 — Saturation

Bases at ~98% can't resolve fine differences; capability duels need bases at 60–85% or only collapse threshold answers. Small interventions below verdict resolution need larger intervention or family cards. Empty counts aren't automatic capability if not corrected.

## Gnom findings

Current production Gnom v5 k-fold artifact schema `MERNIK.gnom.multinet.v5`, 75 nets, 166,675 params, OOF mean **0.527**, 5-fold within-family ×3 seeds. Family scores: `rl17 +0.738`, `lfm3 +0.659`, `rl4b +0.615`, `rl9b +0.489`, `ling_moe +0.134`. KLD labels are what Gnom learned; imatrix proxy baseline loses; static size not enough; MoE weak without routing features.

**Gnom v5 water-fill + v5 on Ling-3.0-tiny**, `alpha=2.4`, vs old + NETPURE:

| budget | build | MiB | PPL | KLD mean | KLD median | KLD max |
|---:|:--|---:|---:|---:|---:|---:|
| 4500 | stock Q4_K_M | 4600 | 13.327 | 0.114020 | 0.048512 | 14.354789 |
| 4500 | NETPURE | 4507 | 13.503 | 0.095092 | 0.039573 | **8.715995** |
| 4500 | WFGNOMV5 | 4516 | **13.0555** | **0.070794** | **0.028326** | 9.388152 |
| 5100 | NETPURE | 5091 | 13.4271 | 0.089046 | 0.037072 | **9.071382** |
| 5100 | WFGNOMV5 | 5116 | **13.1289** | **0.050744** | **0.019695** | 9.858137 |
| higher budget, not matched | stock Q6_K | 6198 | 12.69 | 0.022102 | 0.008468 | 4.612892 |

Greedy NETPURE still owns max tail in matched-budget rows; water-fill buys mean/median/PPL. Greedy v5 top-down `GNOMV5TD`, older `WATERFILL`, `WFGNOMV5`, `NETPURE` comparisons are in `FUSION.md`, `provenance/waterfill`, HF mirrors. **Stock Q4_K_M +470 MiB vs allocator can tie tasks but lose KLD/PPL/size; stock Q4 at Q4 budget can pay physics price; stock Q6_K at higher budget isn't matched.**

**First MoE Ling NETPURE-4500:** 4507 vs stock Q4 4600 MiB; KLD mean .0951 vs .1140; median .0396 vs .0485; max 8.72 vs 14.35; RMS Δp 8.588 vs 9.405; same-top +1.08pp; PPL canary worse +1.3%; HE/HE+ stock vs NETPURE 0/3 noise; stock Q6_K at 6198 separate ceiling. Q4-class win, not Q6 match.

**Spark-X2.6-4B shelf** at matched ~2255 MiB: Gnom 18.3646 PPL / KLD max 14.17; LAWONLY 18.6080 / 18.71; SMSE 19.2660 / 17.77; stock Q4 20.6148 / 17.65; separate stock Q8 at 4172 MiB better KLD but not matched size. Gnom vs SMSE empties p=.035 uncorrected, not result after multiple comparisons. HE/HE+ mostly 0/3 noise. Stock Q4 in this section is ~2475 MiB vs ~2255 MiB arms; don't merge its numbers with the separate Spark-X2.5-4B KLD table.

**Ornith-1.5-9B blind Gnom vs SMSE @5300-scale:** Gnom + SMSE capability tie 0/3; Gnom leads empties but p=.23; Gnom NETPURE KLD closest inside noise; SMSE raw task count higher but not significant; separate stock Q4 +470 MiB loses fidelity badly. Pre-registered 9B conclusions, not retrofitted.

## Smoothing v2 — parked, not dead

Smoothing v1 was falsely filed dead because probe measured wrong object. Exact fold reopens:

- Scale only `ffn_up` by `1/s`; inverse-scale activation `x/s`.
- Probe measures `Wx` vs `Q(W') (x/s)`, not `W'` vs `Q(W')`.
- Spark-X2.5-1.7B, wiki 302 chunks, F16 ref; stock Q4_K_M PPL 62.08 KLD mean .409913; MERNIK+Gnom 1056 PPL 65.29 KLD .266588 vs stock KLD .409913; smoothing arms recorded in original §0 / `FUSION.md`.
- Smooth α=.05: PPL 50.13, KLD .410661, PPL −19% vs stock but KLD not stock win; α=.10: PPL 42.70, KLD .430432, PPL −31%, KLD +5%; α=.20: PPL 57.19, KLD .331247, PPL −7.9%, KLD −19.2%. **No free lunch; parked, not dead.** Stock Q4 rejects smoothing; MERNIK+Gnom exposes real PPL/fidelity curve.
- **Zaya1.5 MoE input-side smoothing (2026-12-13/14):** `smooth_quant.py` adapted for experts (BF16 reshape, `gate_up_exps` scales from `ffn_gate_inp` in_sum2 proxy, fold into `ffn_norm`; `ffn_gate_inp` itself excluded — F32-kept router, double-fold into same norm). Gnom-5200 allocation on smoothed BF16 source, wiki KLD vs Q8_0 ref: α=0 mean .5597 (b512) / α=.2 mean .7297, median .1120 vs .0931, RMS 14.205 vs 12.915, same-top 59.361 vs 62.322 (b2048) / α=.3 mean .9319, median .1390, RMS 15.385, same-top 56.249 (b2048) — **monotonically worse with α**. Fake-quant expert probe (`scripts/smooth_moe_probe.py`) showed only −1.8% block error at α=.2 (in-side −1.5%, down-side ~0), i.e. weight-space probe flatters smoothing vs real KLD (imatrix scale search mismatch + cross-layer compounding). HumanEval (temp .6, top-p .95, top-k 40, min-p .05, ctx32768, max_tokens16384): unsmoothed Gnom-5200 HE 154/164, HE+ 141/164, empties 3; smooth α=.2 HE 154/164, HE+ 143/164, empties 4; smooth α=.3 HE 154/164, HE+ 142/164, empties 4. All three HE-identical; HE+ spread is 2 tasks (noise-level on 164). KLD ≠ capability on this family: fidelity worsens monotonically with α while task scores stay tied.

## Other parked / negative experiments

- `scripts/fuse_layers.py`, `RINIQ`, `RINIQ-NEXT`, `MiMo`, `Ornith`, `OxCoder`, `MTP`, `SAGA`, `FrogNano`, `K2`, `Mellum`, `Sensenova`, `Ling`, `MiniCPM`, `Spark` family results aren't generalized. Family cards carry numbers.
- `MTP head grafting`: 15-tensor MTP donor, draft engages, economics negative; mechanics proven not beneficial.
- `TDN / norms shield`, `tree_alloc`, `RankNet`, `RDO`, `multi-task`, `smooth`, `SSIM`, `GPQA`, `silence`, `water-fill` negative/parked variants are recorded in original + `gnom` history; don't resurrect without precise retest.
- **Silence is signal** in earlier shelf results, but decisiveness depends on finetune; verify per family. **KLD/PPL/capability** can conflict; verdict column decides per pre-registered protocol.

## Low-bit tier ladder — TQ vs IQ measured (2026-12-12)

Weight-space error vs BF16 on Spark-X2.5-1.7B (imatrix on, rest of model at Q5_K, one class varied; relMSE = SSE/||w||² per class aggregate):

| tier | bpw | ffn_down relMSE | ffn_down cos | attn_proj relMSE |
|---|---:|---:|---:|---:|
| IQ1_S | 1.5625 | 0.2610 | 0.8801 | 0.0603 |
| TQ1_0 | 1.6875 | 0.6624 | 0.6915 | 0.1610 |
| IQ1_M | 1.75 | 0.2257 | 0.8946 | 0.0528 |
| IQ2_XXS | 2.0625 | 0.1263 | 0.9392 | 0.0303 |
| TQ2_0 | 2.0625 | 0.6624 | 0.6915 | 0.1610 |
| Q2_K | 2.625 | 0.0781 | 0.9606 | 0.0188 |
| IQ2_S | 2.5625 | 0.0670 | 0.9676 | 0.0162 |
| IQ3_XXS | 3.0625 | 0.0360 | 0.9823 | 0.0090 |

- Per-tensor: `TQ1_0` beats `IQ1_S` on **0/28** ffn_down tensors and **0/56** attn tensors. No per-layer refuge for plain ternary PTQ on ordinary weights.
- `TQ1_0`/`TQ2_0` hold identical ternary values (only packing differs, lossless conversion; llama.cpp PR #8151). They are for ternary-trained models (TriLM/BitNet); PTQ to ternary on a normal checkpoint is near-random downstream (independent bench: TQ PTQ AUC ≈0.50, exact-QAT 0.89, still below 2–3-bit IQ). `IQ1_S` is already an optimized ternary lattice (2048-entry codebook + per-32 scale/shift), which is why it beats plain TQ at fewer bits.
- `IQ1_M` dominates `IQ1_S` (same codebook, finer scales/shifts; upstream PR #6302 PPL table agrees). `IQ2_S` dominates `Q2_K` (fewer bits, lower error on both classes above).
- Legacy `Q4_1` (5.0 bpw) / `Q5_1` (6.0 bpw) are dominated by K-quants: llama.cpp Llama-3-8B table — Q4_1 +0.4511 PPL at 4.78G vs Q4_K_M +0.1754 at 4.58G; Q5_1 +0.1062 at 5.65G vs Q5_K_M +0.0569 at 5.33G. Not ladder candidates (speed/compat only).
- Ladder decision: removed `IQ1_S`, `Q3_K`, `TQ1_0`, `Q2_K` from `TIER_ORDER`. `IQ3_S` covers Q3_K's bitrate (3.44 vs 3.4375 bpw) with codebook+imatrix; Fracture Q3 legs remain training labels, not allocator rungs. Squeeze dungeon is now `IQ1_M`.
- Zaya low-budget context (dry-run/preflight): at `size=4000` even the IQ1 floor estimates 4211 MiB (infeasible with default pins); at `4800` real below-4 exposure is SMSE 30 tensors/541 MiB < sMAPE 33/546.5 < Gnom 36/633 — SMSE's sub-4 toxicity spreads upgrades, Gnom bottom-up behaves barbell-like. Detail in `docs/zaya1.5-8b-diffusion-quants.draft.md`.

## GPTQ via llama.cpp-native Gram capture (2026-12-17/18)

Pipeline (no transformers stack): patched `llama-imatrix` taps Gram matrices
per tensor/expert (`LLAMA_IMATRIX_GRAM_DIR`, GPU cuBLAS accumulation,
append-parts/host-buffered flush, gram-only fast path) — patch saved as
`patches/llama-imatrix-gram-gptq.patch` (fork commit `43f9fe5b7`, base
upstream `05acd0303`). GPTQ compensation packs directly into native
Q4_K/Q6_K payloads (`scripts/gptq_q4k_spike.py`, `scripts/gptq_q6k.py`,
surgical apply in `gptq_q4k_apply.py` / `gptq_apply_dense.py`); IQ lattice
types use block-granularity GPTQ through ggml's own quantizer via ctypes
(`scripts/gptq_ggml.py`, adapted from the MIT-licensed Abyss block-GPTQ).
Calibration corpus: RL reasoning v0.2 (A=131KB/30,720 tok, A+B=262KB/61,440 tok).
Wiki is kept as exam only — no wiki calibration (would be fitting to the test).

Zaya1.5 wiki KLD (b2048, Q8_0 ref; mean/median/max/RMSΔp/same-top):

| build | mean | median | max | RMS | same-top |
|---|---:|---:|---:|---:|---:|
| Gnom-5200 RTN | 0.5597 | 0.0931 | 156.4 | 12.915 | 62.322 |
| Gnom-5200 + GPTQ @30k | 0.6307 | 0.0855 | 310.0 | 13.038 | 62.925 |
| Gnom-5200 + GPTQ @61k | **0.5040** | **0.0786** | 212.0 | **12.064** | **64.361** |
| Gnom-4500 RTN | 1.6264 | 0.3858 | 199.3 | 18.982 | 38.463 |
| Gnom-4500 + GPTQ Q4-only | 1.7316 | 0.3842 | 160.6 | 19.483 | 38.476 |
| Gnom-4500 + GPTQ Q4+IQ | 1.7091 | 0.3885 | 140.5 | 18.970 | 38.013 |
| Stock Q4_K_M RTN | 1.2006 | 0.2450 | 121.5* | — | — |
| Stock dense GPTQ one-shot @61k | 0.6999 | 0.1089 | 113.9 | 13.585 | 59.470 |
| Stock dense GPTQ sequential (2-layer chunks) | 0.6988 | 0.1096 | 320.9 | 13.579 | 59.217 |
| Xylolabs Q4_K_M (external) | 0.3248 | 0.0524 | 121.5 | 10.745 | 69.842 |

\* Xylolabs max shown for scale; stock RTN max from earlier protocol run.

Findings:

- Token scaling flips sign at Q4 grid: 30k tok GPTQ loses to RTN on wiki (0.6307),
  61k tok wins (0.5040). Held-out RL sweep: damp 0.1 + shrinkage 256 already
  optimal (flat basin); dense damp 0.03 ≈ 0.1 within noise.
- Sequential (chunkwise recapture on hybrid trajectory) ≈ one-shot on wiki
  (0.6988 vs 0.6999): cross-layer drift is **not** the dense failure cause.
  Per-slice held-out RL→wiki Hessian wins everywhere (attn 8–9×); the wiki loss
  is distribution-tail driven, not per-tensor.
- Low budget (4500, down experts at IQ2_XXS): RL-calibrated compensation hurts
  wiki mean at coarse grids despite 30–60% held-out RL Hessian wins; median
  unchanged, max improves (199→141 with IQ compensation). IQ packers via
  `ggml_quantize_chunk` validated (roundtrip-exact vs gguf dequantize).
- HumanEval (Gnom-5200 GPTQ @30k): HE 154 = RTN, HE+ 142 vs 141, empties 4 vs 3 —
  duel noise on all columns vs both RTN baseline and Xylolabs.
- FP-space compensation + requantize (double rounding) is dead:
  wiki 1.4393 vs RTN 0.5597 on Gnom-5200. Native-grid packing required.
- EmbD blind spot measured (Spark-X2.5-1.7B, 2026-12-28): the sweep pool
  excluded `EMBD_PIN_TYPES` by construction, so Fracture labels never
  measured token_embd/output (router/MTP absence is harmless — binary law
  pins them F32/F16 regardless). Probe with `--include-embd` in
  `group_damage_sweep.py` (global unit = token_embd, tied head):
  Q5_K→Q4_K damage_kld +0.0187 (median +0.0091, same_top −1.8pp);
  Q5_K→IQ3_S +0.1947 (median +0.0747, same_top −10.4pp) — steep below Q4.
  IQ2_XXS embd drop is not quantizable via llama-quantize's
  token-embedding flag, so IQ3_S is the practical embd floor through
  stock tooling. Records: Q4 appended to `damage_17_rlmini.jsonl`,
  IQ3_S as standalone leg `damage_17_embd_iq3s.jsonl`. Until embd labels
  enter training (v5.3.2), `--free-pins` demoted embd blind (missing
  netpred = damage 0). Pipeline fixed without allocator hacks: unit tags
  for non-blk tensors are now name-derived (`token_embd`/`output`) instead
  of collapsing to `global` (sweep/predict/classifier), `build_features`
  emits embd rows (zero timp, real weight stats), and predict aggregation
  includes embd in the pool. Regenerated Spark17 netpred predicts embd
  Q5→Q4 damage 0.0075 (measured 0.0187); free-pins dry-run at 900 MiB now
  assigns token_embd Q4_K from prediction instead of blind IQ demotion.
  Keep pins on for shipped builds until embd labels enter training.

## Gnom v5.3.2 policy path, LOMO v1, SOOM (2026-12-29)

EmbD blind spot closed end-to-end. Measured Q5_K→Q4_K embedding/head
damage: Spark-X2.5-1.7B tied +0.0187 (IQ3_S +0.1947), Spark-X2.5-4B
tied +0.0138 (IQ3_S +0.1165), MiniCPM5-2B token_embd +0.0003 /
output +0.0102 — on 2B, `output` is the single most damaging unit of
170 to demote. v5.3.1 could not see any of this: features had no
embd rows, unit tags collapsed to `global` in the allocator lookup
(free-pins demoted embd at damage 0.0 — fixed), and v531 predicts
2B output at −0.0003 (rank 142/170 vs measured #1); dry-runs show
v531+free-pins demoting embd/output at every budget 1300–2500 MiB.

v5.3.2 replaces damage-table → greedy with a hybrid policy net
(`scripts/train_policy_gnom.py`): pooled v54 unit features (v53 +
`is_token_embd`/`is_output` indicators — in v53 embd and output are
indistinguishable) + budget features → tier-classification head
supervised by measured-damage teacher maps (`policy_teacher_maps.py`)
+ damage_kld regression head. `main.py --policy` projects the map
(pin law + exact-size repair); production stays v5.3.1 until the
calibration build exam passes. First train: tier accuracy 0.971 on
unseen units, damage Spearman 0.88 (unit split); in-family damage
predictions: rl17 embd 0.017 (measured 0.019), 2B output 0.0097–0.0101
(measured 0.0102).

**LOMO v1** (`scripts/lomo_v1.py`, protocol in evaluation.md): strict
family holdout, regret vs measured-curve oracle + canonical Spearman
+ embd slice gate. Holdout policy artifacts score Spearman 0.37
(rl17, timp −0.13) / 0.30 (2B, timp 0.27) — below the canonical 0.45
bar (state of the multitask damage head; the tier maps are the
product), core regret@mid 1.07–1.17 (rl17) and 1.11–1.44 (2B) vs
timp 1.25–2.01.

**SOOM** (`scripts/soom.py`): adding rl17 data moves rl17 allocations
(churn ≤0.42, damage ↓, embd Q4→Q5 at loose budgets) with ≤11% churn
and flat regret on 2B/lfm3; adding MiniCPM5-2B fixes both embd tiers
on 2B (token_embd Q5→Q4, output Q4→Q5) with ≤7% churn on rl17. No
harmful cross-model interference in the tested additions — retrains
with new families look safe to ship once build-KLD calibration passes.

## 2026-12-30/31 lab log: build exam, MoE zero-shot, ultra-small, GPTQ calibration

**Build exam closed** (`scripts/policy_exam.py`, wiki KLD vs BF16 ref):
v5.3.2 wins tight Spark-1.7B budgets (0.278 vs v531 0.310 @1000;
0.211 vs 0.250 @1080) and large MiniCPM5-2B budgets (0.039 vs 0.048
@1900), ties 2B@1700, loses Spark @1160 (0.207 vs free-pins 0.163).
v531/v531fp saturate on 2B (caps 1592/1470 MiB) while policy tracks
target within ~5 MiB. Policy max-KLD tails on 2B are 3.3–3.6 vs
5.1–8.2. `--pin-small-tier` default switched F16→Q8_0 after the
matched A/B (2B mean 0.0623→0.0561 @1500, 0.0479→0.0455 @1700,
0.0394→0.0339 @1900; Spark neutral/lossy mean but better tail @1160);
F16 stays as the ultra-large-budget switch. Exam harness now starts
each cell with a fresh log/build, parses the last KLD block, and warns
on size mismatch.

**First unseen-MoE policy result (Zaya1.5-8B-Diffusion, family
`ling_moe`):** allocation-only v5.3.2 (no GPTQ) beats v5.3.1 and stock
quants on the Q8-reference wiki protocol: @5200 mean 0.4376 vs v531
0.5597 / Q4_K_M 1.2006; @6140 0.3258 vs v531 0.4334 / Q5_K_M 0.4737
(bigger file). Wiki single-chunk max is a reference artifact for this
arch (336.9/144.2): on a 64-chunk rl_reasoning slice against the same
Q8 ref, max is 68.6/52.7 with no outlier (mean 0.738/0.639, same-top
69.2/74.4). Details in `docs/zaya1.5-8b-diffusion-quants.draft.md`.

**Ultra-small budgets:** policy projection aborted below the all-Q4
base because `Q4_K→IQ4_NL` saves exactly 0 MiB on 128M-element expert
tensors and single-rung repair treated that as a wall. Repair now jumps
zero-saving rungs to the nearest cumulative-saving tier (regression
test `tests/test_project_repair.py`). Zaya @3200 (actual 3313 MiB)
then builds: wiki mean 2.914 / same-top 20.2% vs stock IQ2_M 3.193 /
17.8% (3094 MiB) — "not collapsed", but both arms are near-dead by
KLD. Failure mode at this size is **thinking rumination**, not gibberish:
HumanEval/0 re-derives the same trivial solution repeatedly and hits
the token cap without a final answer; HE pace drops from ~59 s/task
(@5200, Dec) to ~140–160 s/task with 4–8/20 capped at 16384 tokens,
so full batteries are impractical there.

**GPTQ on a tiny budget did not help HE.** Q4-only compensation
(rlAB2 Grams, damp 0.1, shrink 256) on the Zaya @3200 allocation:
paired first-20 HE pass@1 base 0.70 vs GPTQ 0.45 (base-only wins 5,
GPTQ-only 0), with 4 vs 8 empty/capped. First-8 prefix: base 0.75,
Bartowski-v6-calibrated GPTQ 0.50, rlAB2-GPTQ 0.375 — n=8 noise, but
no positive signal. Caveat: calibration corpora are long reasoning
documents while HE prompts are short code tasks; the new
`corpus/rl_reasoning_v0.3.{raw,jsonl}` (273 records, 14 languages,
separate short `user` fields — 136/273 <300 chars — plus
`thinking`/`answer`) is meant to close that mismatch. The `.raw` keeps
`=== RL/<tag> #id ===` headers for A/B tooling; strip them
(`HEADER_RE`) before imatrix/GPTQ capture.

**Gram-capture tooling note:** only Gram capture needs the patched
`llama-imatrix`; apply/pack and serving run on stock llama.cpp. Newer
llama.cpp writes split suffixes into Gram keys
(`blk.N.ffn_x_exps.weight#s30.expE`); `load_expert_manifests` expects
the bare tensor name, so normalize `re.sub(r"#s\\d+", "", key)` and
build a flat symlink dir with a merged manifest before
`gptq_q4k_apply.py`. Embedding lookup (`token_embd`, `get_rows`)
produces no Gram — compensation is a matmul-only mechanism; the embd
lever remains its allocation tier.

**HE runner streaming:** `scripts/run_humaneval.py` now appends each
result and a `<out>.generations.log` sidecar (reasoning + content +
elapsed + completion tokens) per task, so killed batteries leave
scorable prefixes. Score prefixes with a matching subset problem file
and `multiprocessing.set_start_method("fork")` (forkserver fails from
stdin/`-c`).

**HE prefix comparison, Zaya @3200 (2026-12-31).** Same first-20
lexicographic HumanEval IDs (`0,1,10,100–115,11` — a fixed arbitrary
subset, not easy→hard), same Dec sampling (temp .6 / top-p .95 /
top-k 40 / min-p .05 / ctx 32768 / max 16384), scored with EvalPlus
on the matching subset problem file:

| Arm | pass@1 (20) | empty/capped | s/task | tok/task |
|---|---:|---:|---:|---:|
| policy @3200, no GPTQ | **0.70** | 4 | 140 | 9220 |
| + GPTQ v0.3 long (~262k tok capture) | 0.65 | 6 / 6 capped | 160 | 10529 |
| + GPTQ v0.3 corpus | 0.55 | 7 / 6 capped | 146 | 9641 |
| + GPTQ rlAB2 (long docs) | 0.45 | 8 / 9 capped | 164 | 10654 |
| + GPTQ Bartowski-v6 | 0.45* | 10* | 153 | 9999 |

\* Bartowski arm's server was killed after task 15; tasks 16–20 are
runner-caught connection-error empties, so its 20-row number is
understated. On the 10 tasks where it actually emitted code the
ordering was base 1.00 / Bart 0.90 / v0.3 0.80 / rlAB2 0.70 — a
selection-biased prefix (failures excluded), not a ranking. The five
missing Bartowski tasks could plausibly have moved its full-prefix
score either way.

Read of the result: the 262k-token v0.3 capture (85 chunks × 3072)
improved the GPTQ arm to 0.65 — best GPTQ result, still below the
no-GPTQ base (0.70) — and cut empties vs the 61k run, supporting both
the domain-mismatch hypothesis (v0.3: multilingual records, short
`user` fields + `thinking`/`answer` records) and "more calibration
tokens help". **Scope note: every GPTQ arm in this table is Q4_K-only
compensation** (`scripts/gptq_q4k_apply.py`, ~22–23 expert tensors);
the IQ1/IQ2 expert mass that dominates a 3200 MiB file is untouched,
so these numbers bound the Q4-only variant, not GPTQ in general. Next
lever is IQ block-GPTQ (`scripts/gptq_ggml.py`) on the expert mass.
Corpus `corpus/rl_reasoning_v0.3.{raw,readable.raw,jsonl}`
(273 records, 14 languages, 136/273 `user` fields <300 chars; `.raw`
headers stripped before capture) and the HE prefix artifacts are
committed as evidence.

### 2027-01-01: v533 metric heads + v533.1 multi-risk repair (A/B KLD wins)

Policy v533 (`gnom_policy_v533_metrics.safetensors`) adds auxiliary
regression heads for the other measured label metrics
(`damage_kld_max`, `damage_kld_median`, `damage_dp_rms`,
`damage_same_top`) alongside the original mean `damage_kld` head.
Aux-head validation Spearman on the 6-family pool: median 0.876,
same-top 0.760, dp_rms 0.650, max 0.495 (tail is noisy); mean-damage
head improved 0.820 -> 0.849, tier acc 0.944 -> 0.950.

v533.1 is a **repair-ordering** change only (same artifact):
`predict_map(..., risk_mode="multi")` / `--policy-risk multi` builds a
standardized composite risk
`z_mean + 0.5 z_max + 0.5 z_median + 0.3 z_dp_rms - 0.3 z_same_top`,
passed through `exp` for positivity; the greedy repair then ranks
units by composite risk/byte. The mean-only path stays available via
`--policy-risk mean`; **multi became the default after the A/B wins
below** (composite weights are first-test values, not calibrated).

Paired build+KLD A/B, same v533 artifact, same imatrix, wiki first 64
chunks (`-c 1024 -b 2048 -ub 2048 -s 7`); Qwen ref = Q8_0 wiki64,
Spark ref = BF16 wiki:

| Cell | Risk | Mean | Median | p99 | Max | Same-top |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B @5500 (5508 MiB) | mean | 0.03024 | 0.01390 | 0.1748 | 22.73 | 92.45% |
| Qwen3.5-9B @5500 | **multi** | **0.02650** | **0.01061** | **0.1674** | 22.10 | **93.35%** |
| Qwen3.5-9B stock Q4_K_M, no imatrix (5562 MiB) | — | 0.04419 | 0.01758 | 0.2980 | 22.84 | 91.75% |
| Spark-X2.5-1.7B @1000 | mean | 0.3064 | 0.1862 | 1.970 | 12.51 | 74.46% |
| Spark-X2.5-1.7B @1000 | **multi** | **0.2822** | **0.1697** | **1.838** | **11.52** | **75.46%** |
| Qwen3.5-9B @4500 | mean | 0.1592 | 0.0829 | 1.408 | **17.47** | 83.24% |
| Qwen3.5-9B @4500 | **multi** | **0.0989** | **0.0536** | **0.817** | 21.31 | **85.90%** |
| Spark-X2.5-1.7B @600 | mean | 2.7239 | 2.3125 | 9.149 | **15.98** | 31.82% |
| Spark-X2.5-1.7B @600 | **multi** | **2.1847** | **1.8439** | **8.220** | 17.10 | **38.36%** |

Multi wins mean/median/p99/same-top on all four pairs; gains grow as
the budget tightens (Spark @600 same-top +6.5 pp). Mechanism visible in
dry-run tier counts: multi shifts IQ1 -> IQ2 and protects tail units
(Qwen4500 IQ1 22->4 / IQ2 26->41; Spark600 IQ1 61->49 / IQ2 13->29).
The single max chunk can be slightly worse at sub-Q4 budgets even when
p99 improves — tail outlier remains an open issue. At the extreme
Spark @400 dry-run multi collapses all units to IQ1 (140 tensors, Q4=0)
vs mean keeping 22 Q4 — greedy repair pathology under deep descent,
not yet built/scored.

Reference points: stock Q4_K_M (quantized without imatrix, 5562 MiB)
on Qwen3.5-9B wiki64 = mean 0.04419 / p99 0.298 / same-top 91.75%, so
both MERNIK @5500 arms beat it clearly. Q4_K_M `--dry-run` type map is
identical with/without `--imatrix` (imatrix changes values, not tier
assignment).

Null A/B: on Zaya1.5-8B @5200 the mean and multi repair produced
**byte-identical** GGUFs (same md5; 1203 tensors = 77 Q4_K + 1 Q5_K +
361 Q8_0 + 40 F16 + 722 F32) and identical wiki-64 KLD (0.4546 mean /
0.0817 median / 8.78 p99 / 64.12 same-top). At that size the MoE map is
mostly pinned Q8 experts + Q4 floor, so repair ordering has no freedom
to change tiers — multi is neutral there, not harmful. The earlier
v5.3.2 Zaya numbers (0.4376 @5200, 0.3258 @6140) used the full wiki pass
and the older artifact; the two protocols are not directly comparable.

## Historical corrections

- Gnom-0.1 vs v5 schemas differ; old "150 params" does not describe production v5 k-fold. Old `gnom/README` itself has earlier negative Gnom-0.2 experiments; current production section in this repo says v5.3.1 artifacts merged; use actual shipped artifact metadata + generated `netpred`, not historical FAIL headings.
- `L4` doesn't say F32 rank-1 gets quantized; F32 pins are outside budget. `ssm_conv1d` F32 + forced types are pinned.
- `MTP` output/token embeddings Q5 vs MTP F16 distinct.
- `PPL` no longer teacher; KLD-family targets.
- `SMSE`, `Gnom`, `MSE`, `SMAPE` aren't cross-model rankings.
- `README` tag front matter removed for GitHub rendering; model cards may retain HF front matter where relevant.
