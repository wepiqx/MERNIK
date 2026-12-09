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

## Other parked / negative experiments

- `scripts/fuse_layers.py`, `RINIQ`, `RINIQ-NEXT`, `MiMo`, `Ornith`, `OxCoder`, `MTP`, `SAGA`, `FrogNano`, `K2`, `Mellum`, `Sensenova`, `Ling`, `MiniCPM`, `Spark` family results aren't generalized. Family cards carry numbers.
- `MTP head grafting`: 15-tensor MTP donor, draft engages, economics negative; mechanics proven not beneficial.
- `TDN / norms shield`, `tree_alloc`, `RankNet`, `RDO`, `multi-task`, `smooth`, `SSIM`, `GPQA`, `silence`, `water-fill` negative/parked variants are recorded in original + `gnom` history; don't resurrect without precise retest.
- **Silence is signal** in earlier shelf results, but decisiveness depends on finetune; verify per family. **KLD/PPL/capability** can conflict; verdict column decides per pre-registered protocol.

## Historical corrections

- Gnom-0.1 vs v5 schemas differ; old "150 params" does not describe production v5 k-fold. Old `gnom/README` itself has earlier negative Gnom-0.2 experiments; current production section in this repo says v5.3.1 artifacts merged; use actual shipped artifact metadata + generated `netpred`, not historical FAIL headings.
- `L4` doesn't say F32 rank-1 gets quantized; F32 pins are outside budget. `ssm_conv1d` F32 + forced types are pinned.
- `MTP` output/token embeddings Q5 vs MTP F16 distinct.
- `PPL` no longer teacher; KLD-family targets.
- `SMSE`, `Gnom`, `MSE`, `SMAPE` aren't cross-model rankings.
- `README` tag front matter removed for GitHub rendering; model cards may retain HF front matter where relevant.
