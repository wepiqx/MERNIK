![MERNIK](../assets/MERNIK-BANNER.jpg)

# Zaya1.5-8B-Diffusion — MERNIK quants

**Base:** `Zyphra/ZAYA1.5-8B-Diffusion`, `ZayaForCausalLM`, `zaya1`, `BF16` source `Zaya1.5-8B-Diffusion-bf16.gguf`.
**Quantized with [MERNIK](https://github.com/wepiqx/MERNIK).** `1163`; `n_tensors=1163`; `n_layers=40`; `MoE`, `16` experts, top-1; `AR` mode only. `diffusion` / multi-token acceleration not supported in llama.cpp; converter filters `diffusion_output_layer`, `diffusion_markov_head`. `Gnom v5.3.1`, `SMSE`, `Q4_K_M`, `Q5_K_M`, `Q8_0`, `Q3_K`, `Q3_K_S`, `Q3_K_M`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8`. Source also has `F32`; outputs `F32`, `F16`, `F32` norms etc.

*Quantized model files can take a moment to load; please wait.*

## Files + tensor distribution

| File | Size MiB | Tensors | Distribution |
|:--|---:|---:|:--|
| `Zaya1.5-8B-Diffusion-Q4_K_M.gguf` | `5354.4` file / `5339.3` payload | `1163` | `F32 922→154.2`; `Q4_K 200→3706.9`; `Q6_K 41→1478.2`; attn `Q4×140 Q6×20`, embd `Q6`, `ffn_down Q4×20 Q6×20`, `norms F32`. |
| `Zaya1.5-8B-Diffusion-Q5_K_M.gguf` | `6178.1` file / `6163.0` payload | `1163` | `F32 922→154.2`; `Q5_K 200→4530.6`; `Q6_K 41→1478.2`; output `Q5_K`, token `Q5_K`, attn `Q5×140 Q6×20`, embd `Q6`, `ffn_down Q5×20 Q6×20`, `norms F32`. |
| `Zaya1.5-8B-Diffusion-MERNIK-SMSE-5200-pin5.gguf` | `5289.3` | `1163`, assigned `1203` | `F32 922→154.4`; `F16 160→400.0`; `Q4_K 77→4212.0`; `Q5_K 3→440.0`; `Q8_0 1→68.0`; total `5274.4`; `mismatch=0`; `pin-small=5`, `SMSE`, `size=5200`. |
| `Zaya1.5-8B-Diffusion-MERNIK-Gnom-v531-5200.gguf` | `5289.8` | `1163`, assigned `1203` | `F32 922→154.4`; `F16 160→400.0`; `Q4_K 78→4248.0`; `Q5_K 1→352.0`; `Q6_K 1→52.5`; `Q8_0 1→68.0`; total `5275`; `mismatch=0`; `Gnom`, `size=5200`. |
| `Zaya1.5-8B-Diffusion-MERNIK-Gnom-v531-6140.gguf` | `6222.8` | `1163`, assigned `1203` | `F32 922→154.4`; `F16 160→400.0`; `Q4_K 52→2664.0`; `Q5_K 3→484.0`; `Q6_K 16→1417.5`; `Q8_0 10→1088.0`; total `6208`; `mismatch=0`; `Gnom`, `size=6140`. |
| `Zaya1.5-8B-Diffusion-Q8_0.gguf` | `9085.8` file / `9070.7` payload | `1163` | `F32 922→154.2`; `Q8_0 241→8916.5`; attn `Q8×160`, embd `Q8`, `ffn_down Q8×40`, `norms F32`. Q8 reference `.dat`, not BF16. |

### Gnom vs SMSE `size=5200`

Matched `size`, `pin-small`. `SMSE` `Q4=77 Q5=3 Q8=1 F16=160 F32=922`. `Gnom` `Q4=78 Q5=1 Q6=1 Q8=1 F16=160 F32=922`. `SMSE` output total `5274.4`; `Gnom` `5275`. `Gnom` `Q4+Q6+Q8` vs SMSE `Q4+Q5+Q8`, etc. No other claim.

### `Q5_K_M` vs `Gnom` `size=6140`

`Q5_K_M` payload `6163`, output `6178.1`. `Gnom` `size=6140`, output `6222.8`; `size` target not output guarantee. `Gnom` output `Q4=52`, `Q5=3`, `Q6=16`, `Q8=10`, `F16=160`, `F32=922`, total `6208`. `Q5_K_M` distribution + KLD verified; `Q5_K_M` vs `Gnom` results below. Requested `Gnom` slightly smaller; actual output wasn't smaller than Q5_K_M in test.

## KLD + PPL results

**Protocol:** `wiki.test.raw`, `n_ctx=1024`, `-c1024`, `-s7`, `-ngl99`, `Q8_0` KLD reference `.dat`, `save-all-logits`, `kl-divergence`. KLD `-b/-ub` per table. KLD + PPL come in one KLD run; **PPL column on `Zaya1.5` + wiki explodes in llama.cpp; KLD + Δp + same-top + KLD tails are measured; PPL not used**. No `HE`. `Q8_0` KLD reference created from Q8_0; **not BF16**. `Q8_0` vs Q8_0 not needed. Lower KLD/RMS Δp; higher same-top.

**Wiki max-KLD artifact (2026-12-30 check):** single-chunk max values in these tables (e.g. `Gnom532-5200` max `336.866`, `Q5_K_M` `318.529`) are wiki-reference artifacts for this architecture — llama.cpp PPL explodes on wiki for Zaya and individual reference chunks are anomalous. On our rl_reasoning corpus (64 chunks, same Q8-reference setup, `--n-cpu-moe 20` on both sides) `Gnom532` max KLD is `68.6` @5200 / `52.7` @6140 with no outlier (mean `0.738`/`0.639`, same-top `69.2`/`74.4`). Prefer median and 99%/99.9% tails over wiki max when comparing Zaya arms. Stock arms on the same rl64 slice: `Q4_K_M` mean `1.507` / same-top `55.8%` (5354 MiB), `Q5_K_M` `0.910` / `69.1%` (6178 MiB) — `Gnom532` beats both, with the caveat that rl_reasoning is our damage-label corpus (in-domain for Gnom; the neutral-ground comparison is the wiki table).

### `SMSE-5200` + `Gnom-5200`, `-b512`

| Quant | KLD mean | KLD median | KLD max | KLD 99.9% | KLD 99% | KLD 95% | KLD 90% | KLD min | RMS Δp % | Same top p % | Mean Δp % |
|:--|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q4_K_M | 1.2006 | 0.2450 | 121.300 | 44.447 | 22.429 | 5.473 | 1.567 | -0.000112 | 16.432 | 45.864 | -1.347 |
| SMSE-5200 | 0.5599 | **0.0928** | 158.778 | 36.892 | 11.769 | **1.624** | **0.566** | -0.000623 | 12.923 | 62.294 | **-0.085** |
| **Gnom-5200** | **0.5597** | 0.0931 | **156.418** | **36.824** | **11.626** | 1.652 | 0.568 | -0.000536 | **12.915** | **62.322** | -0.069 |
| **Gnom532-5200** | **0.4376** | **0.0769** | 336.866 | **26.925** | **8.730** | **1.245** | **0.456** | -0.000977 | **12.174** | **65.162** | 0.109 |

### `Q5_K_M` + `Gnom` `size=6140`, `-b1024`

`Q5_K_M` `0.4737`, `0.0866`, `318.529`, `30.924`, `9.861`, `1.267`, `0.494`, `-0.000830`, `12.185`, `63.103`, `0.105`. `Gnom size=6140` `0.4334`, `0.0662`, `133.380`, `33.845`, `9.104`, `1.129`, `0.429`, `-0.00105`, `11.670`, `66.711`, `-0.028`. `Gnom` wins `KLD mean`, `median`, `max`, `KLD99`, `KLD95`, `KLD90`, `RMS`, `same-top`, `Mean Δp`; `Q5_K_M` wins `KLD99.9`. `Gnom532 size=6140` (file `6217.8`, `-b1024`): `0.3258`, `0.0475`, `144.193`, `27.877`, `6.600`, `0.754`, `0.300`, `-0.001071`, `10.629`, `70.888`, `0.150` — beats `Q5_K_M` on every column and v5.3.1 on mean/median/tails/RMS/same-top (max 144.2 vs 133.4 excepted). PPL not used. Small budgets architecture-dependent.

### `--pin-small-tier Q8_0` experiment (opt-in, not uploaded)

Same `Gnom` allocations with true F16 pin-small tensors at Q8_0 (`--pin-small-tier Q8_0`); physically F32 tensors unchanged (922). Attn pins: F16 `160` / `400.0` MiB -> Q8_0.

- `5200`: file `5287.8` vs `5289.8`; real `Q4_K 73/3960.0`, `Q5_K 2/396.0`, `Q6_K 2/210.0`, `Q8_0 164/552.5`, `F32 922/154.2`. KLD (`-b1024`; baseline `-b512`, same Q8_0 ref): mean `0.5077` vs `0.5597`, median `0.0879` vs `0.0931`, max `135.834` vs `156.418`, RMS `12.562` vs `12.915`, same-top `63.258` vs `62.322`, Mean Δp `-0.271` vs `-0.069`.
- `6140`: file `6227.8` vs `6222.8`; real `Q4_K 49/2484.0`, `Q5_K 2/396.0`, `Q6_K 16/1470.0`, `Q8_0 174/1708.5`, `F32 922/154.2`. KLD (`-b1024` both): mean `0.4275` vs `0.4334`, median `0.0627` vs `0.0662`, max `177.539` vs `133.380`, 99.9% `33.313` vs `33.845`, 99% `9.243` vs `9.104`, RMS `11.489` vs `11.670`, same-top `67.413` vs `66.711`, Mean Δp `-0.159` vs `-0.028`.

Caveat: KLD reference is Q8_0, so Q8_0 pins are closer to the reference by construction. Keep F16 as default; Q8_0 pin mode stays opt-in and these outputs are not uploaded.

## Findings

- `Zaya` `Q4_K_M` CLI output correct; perplexity `PPL` on wiki explodes; `KLD` still prints. No diffusion acceleration; AR only.
- Small budgets are architecture-dependent. `Zaya` `SMSE-5200`, `Gnom-5200`, `Q4`, `Q5`, `Q3`, `Q6`, `Q8`. `SMSE-2000` `Nanbeige` contrast; `MiMo` contrast; `Zaya` own results.
- `Gnom` zero-shot matching not verified for `Zaya`; `family=ling_moe`, no `Zaya` matching `netpred`; `284/360`, `76` no prediction; `Gnom` `MoE` weak on average, but zero-shot can outperform `SMSE` in some `MoE` runs.
- Wiki `max KLD` is not a reliable Zaya comparator (single-chunk reference artifact — see the KLD protocol note; rl-corpus check shows no outlier).
- Ultra-small budgets inflate *thinking*, not just error: `Gnom532` @3200 target (actual 3313 MiB; mean KLD 2.914, same-top 20.2%) vs stock `IQ2_M` (3094 MiB; 3.193 / 17.8%). On HumanEval/0 the degraded quant re-derives the same solution repeatedly in reasoning and exceeds 4096 tokens without emitting a final answer — HumanEval pace collapses to ~23 tasks/h (vs ~59 s/task for the 5200 quant in Dec), so HE batteries at this size were abandoned as impractical rather than measured. The failure mode is rumination, not token gibberish.
- `KLD` does not automatically mean capability; `SMSE` + `Gnom` `KLD`, `HumanEval`, `HE+`, `GPQA`. HumanEval `Zaya` sampling if run: `temp=0.6`, `top-p=0.95`, no `top-k`, no `min-p`; not currently run.
