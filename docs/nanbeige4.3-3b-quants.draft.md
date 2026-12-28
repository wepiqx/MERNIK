# Nanbeige4.3-3B quantization notes — DRAFT

Set `MERNIK_DATA_ROOT` to the storage root containing the model and reference
files before running the command examples. Generated run artifacts are
stored under `run-output/`.

**Status:** local draft; generated quants in `${MERNIK_DATA_ROOT}/assets/models`; KLD/PPL not measured yet.

## Source + build

```text
model:     Nanbeige4.3-3B
arch:      nanbeige
source:    ${MERNIK_DATA_ROOT}/Downloads/Nanbeige4.3-3B-BF16.gguf
imatrix:   ${MERNIK_DATA_ROOT}/assets/models/Nanbeige4.3-3B-imatrix.gguf
n_tensors: 201
n_layers:  22
```

Source checkpoint is BF16. Calibration `llama-imatrix` GGUF is `Nanbeige4.3-3B-imatrix.gguf`; builds use `LLAMA_QUANTIZE=~/llama.cpp/build/bin/llama-quantize` or `python main.py --llama.cpp ~/llama.cpp ...`.

### MERNIK builds

```text
size:       2500 MiB target
pin-small:  5
utility:    smse | gnom
```

**SMSE**

```text
output: ${MERNIK_DATA_ROOT}/assets/models/Nanbeige4.3-3B-MERNIK-SMSE-2500.gguf
```

**Gnom v5.3.1 zero-shot**

```text
output:  ${MERNIK_DATA_ROOT}/assets/models/Nanbeige4.3-3B-MERNIK-Gnom-v531-2500.gguf
schema:  v53
artifact: matching-schema Gnom v5.3.1 k-fold `gnom_kfold_v531_36x48x24x8x1`
network: 36→48→24→8→1, 5 folds × 3 seeds, 75 nets
family:  rl4b
```

`rl4b` is a `Gnom` **training-family selector** inside the shipped k-fold artifact, not the model being quantized and not part of the output model name. It selects predictions from the `Gnom` `rl4b` leg (`Spark-4B` + RL damage labels, `rl4b_q4` / `rl4b_q3`, `spark4b` features); output remains Nanbeige4.3-3B. `family=rl4b` was chosen as closest shipped dense `Gnom` family; it is **not** Nanbeige-trained or Nanbeige-matching. Nanbeige itself is dense; `Gnom` zero-shot is strongest on dense, weaker on MoE; matching family + measured calibration would improve results.

`netpred` was generated for Nanbeige + current imatrix + features from `Gnom v5.3.1`; no measured Nanbeige KLD labels required for zero-shot. Generated `netpred`: `run-output/nanbeige4.3-gnom-v531-rl4b-netpred.json`. Model-specific `netpred` stats: `n=88`, `mean≈0.004002`, `std≈0.005873`, `min≈-0.026559`, `max≈0.022197`.

### Standard references

```text
Q4_K_M: ${MERNIK_DATA_ROOT}/assets/models/Nanbeige4.3-3B-Q4_K_M.gguf
Q8_0:   ${MERNIK_DATA_ROOT}/assets/models/Nanbeige4.3-3B-Q8_0.gguf
```

`Q4_K_M` pre-existed; `Q8_0` created from BF16 source with `llama-quantize ... Q8_0`. `Q4_K_M`, `Q8_0`, `SMSE`, `Gnom`, and `Q8_0` reference comparisons are planned, not measured.

Planned evaluation:

```text
PPL + KLD on wiki.test.raw
- Q4_K_M
- Q8_0
- SMSE-2500
- Gnom-v531-2500
- Q8_0 KLD reference logits
```

## Actual tensor distributions

Tensor payload MiB comes from `scripts/audit_tiers.py`; **file MiB** is `os.path.getsize / 2^20`. `norms` are F32 physical in actual output. `SMSE` + `Gnom` target `2498.1 MiB` tensor payload; `size=2500`, actual output file ~`2501.9 MiB` including GGUF metadata/alignment.

### `Nanbeige4.3-3B-Q4_K_M.gguf`

- file MiB: `2455.5`
- tensor payload MiB: `2451.7`
- tensors: `201`

| Tier | Tensors | Tensor payload MiB |
|:--|---:|---:|
| F32 | 45 | 0.5 |
| Q4_K | 135 | 1768.9 |
| Q6_K | 21 | 682.3 |
| **Total** | **201** | **2451.7** |

Class × tier:

```text
attn_proj      Q4_K×78 Q6_K×10
embd           Q4_K×1 Q6_K×1
ffn_down       Q4_K×12 Q6_K×10
ffn_gate_up    Q4_K×44
norms          F32×45
```

### `Nanbeige4.3-3B-Q8_0.gguf`

- file MiB: `4229.3`
- tensor payload MiB: `4225.6`
- tensors: `201`

| Tier | Tensors | Tensor payload MiB |
|:--|---:|---:|
| F32 | 45 | 0.5 |
| Q8_0 | 156 | 4225.0 |
| **Total** | **201** | **4225.6** |

Class × tier:

```text
attn_proj      Q8_0×88
embd           Q8_0×2
ffn_down       Q8_0×22
ffn_gate_up    Q8_0×44
norms          F32×45
```

Q8_0 `llama-quantize` log `model size=7953.53 MiB`, `quant size=4225.56 MiB`, `BPW=8.5008`; `model size` is source BF16 payload, `quant size` is output quantized payload.

### `Nanbeige4.3-3B-MERNIK-SMSE-2500.gguf`

- file MiB: `2501.9`
- tensor payload MiB: `2498.1`
- tensors: `201`

| Tier | Tensors | Tensor payload MiB |
|:--|---:|---:|
| F32 | 45 | 0.5 |
| Q4_K | 89 | 1370.2 |
| Q5_K | 23 | 784.8 |
| Q6_K | 42 | 275.6 |
| Q8_0 | 2 | 66.9 |
| **Total** | **201** | **2498.1** |

Class × tier:

```text
attn_proj      Q4_K×25 Q5_K×21 Q6_K×42
embd           Q5_K×2
ffn_down       Q4_K×20 Q8_0×2
ffn_gate_up    Q4_K×44
norms          F32×45
```

### `Nanbeige4.3-3B-MERNIK-Gnom-v531-2500.gguf`

- file MiB: `2501.9`
- tensor payload MiB: `2498.1`
- tensors: `201`

| Tier | Tensors | Tensor payload MiB |
|:--|---:|---:|
| F32 | 45 | 0.5 |
| Q4_K | 117 | 1509.5 |
| Q5_K | 5 | 685.8 |
| Q6_K | 6 | 39.4 |
| Q8_0 | 28 | 263.0 |
| **Total** | **201** | **2498.1** |

Class × tier:

```text
attn_proj      Q4_K×52 Q5_K×3 Q6_K×6 Q8_0×27
embd           Q5_K×2
ffn_down       Q4_K×21 Q8_0×1
ffn_gate_up    Q4_K×44
norms          F32×45
```

## SMSE vs Gnom diff

Same output size; `64/201` tensors changed tier.

```text
Q6_K → Q4_K   30
Q5_K → Q8_0   21
Q6_K → Q8_0    6
Q4_K → Q6_K    3
Q6_K → Q5_K    3
Q8_0 → Q4_K    1
```

Changed classes:

```text
attn_proj 63
ffn_down   1
```

Distribution-only section; measured KLD/PPL results follow. HumanEval + HumanEval+ measured for `SMSE-2000` vs stock `Q3_K`; not for `Gnom` `SMSE-1800` `Gnom-2000` `Q3_K_S`. Small budgets are architecture-dependent.

## Wiki KLD + PPL results

**Protocol**

```text
corpus:      ${MERNIK_DATA_ROOT}/wikitext-2-raw/wiki.test.raw
chunks:      292
n_ctx:       1024
batch:       Q4_K_M + SMSE -b128; Gnom -b1024 -ub1024; reference saved with -b128
seed:        7
GPU:         llama-perplexity -ngl 99; llama-quantize same llama.cpp checkout
reference:   Q8_0 logits, ${MERNIK_DATA_ROOT}/assets/refs/ref_nanbeige4.3_q8_wiki.dat
KLD base:    Q8_0 output + wiki + same -c1024 -s7, not BF16
metric run:  llama-perplexity --kl-divergence --kl-divergence-base REF.dat
```

KLD + PPL come from KLD runs; no separate perplexity pass. Lower `PPL`, KLD, `RMS Δp`; higher `Same top p`. `Q8_0` KLD=0 because reference + test are Q8_0 itself; Q8_0 is not re-run as a separate KLD arm. BF16 baseline not measured.

Q8_0 references printed `Final estimate PPL=36.6164 +/- 0.36868` when saving logits; KLD table uses `Mean PPL(base)` printed by KLD runs. KLD `min` can be tiny negative numerical noise.

| Quant | PPL(Q) | KLD mean | KLD median | KLD max | KLD 99.9% | KLD 99% | KLD 95% | KLD 90% | KLD min | RMS Δp % | Same top p % |
|:--|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q4_K_M | 39.877 | 0.2477 | 0.0771 | 33.494 | 12.333 | 3.938 | 0.754 | 0.391 | -0.000004 | 10.324 | 81.082 |
| Q8_0 | 35.972 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.000 | 100.000 |
| SMSE-2500 | 35.936 | **0.1449** | **0.0417** | 33.500 | 11.167 | **2.194** | **0.363** | **0.193** | -0.000005 | **7.809** | **85.594** |
| Gnom-v531-2500 | **35.233** | 0.1508 | 0.0456 | **32.846** | **10.798** | 2.277 | 0.399 | 0.211 | -0.000004 | 8.047 | 85.106 |

Uncertainties printed by llama.cpp are in logs. Core results `±`:

```text
Q4_K_M:  PPL 39.877 ±0.404, KLD mean 0.2477 ±0.0023, RMS Δp 10.324 ±0.069, same-top 81.082 ±0.101
Q8_0:    PPL 35.972 ±0.355   (Mean PPL(base); Final estimate 36.616 ±0.369 when saving reference)
SMSE:    PPL 35.936 ±0.358, KLD mean 0.1449 ±0.0018, RMS Δp 7.809 ±0.065, same-top 85.594 ±0.091
Gnom:    PPL 35.233 ±0.348, KLD mean 0.1508 ±0.0018, RMS Δp 8.047 ±0.064, same-top 85.106 ±0.092
```

### Verdict

- **Against `Q4_K_M`:** both `SMSE-2500` + `Gnom-v531-2500` improve PPL, KLD mean + median, KLD 99.9% + 99% + 95% + 90%, RMS Δp, same-top. `Gnom` also improves KLD max. `SMSE` KLD max is roughly tied / very slightly worse. Outputs ~2502 MiB vs Q4_K_M ~2455 MiB, not same-size; Q4_K_M is ~46 MiB smaller but loses these measured quality columns. Q8_0 wins KLD at higher size.
- **`SMSE` vs `Gnom`, matched `2500`:** mixed. `Gnom` wins PPL, KLD max, KLD 99.9%. `SMSE` wins KLD mean + median, KLD 99% + 95% + 90%, RMS Δp, same-top. KLD `min` is numerical noise.
- `Gnom` choice `family=rl4b` is not Nanbeige-matching; per-model `Gnom` training would improve confidence. `SMSE` + `Gnom` both already beat `Q4_K_M` here; **no clear SMSE-vs-Gnom winner**. HF `Gnom-2000`, `Gnom-2500`, `Gnom-3500` outputs uploaded.

### Small-budget `SMSE-2000` vs stock `Q3_K` HumanEval + HumanEval+

Same `ctx=16384`, `reasoning-effort=high`, `cache-ram=1024`, `temp=1`, `top-k=20`, `top-p=0.95`, `min-p=0.05`; `Q3_K` is existing stock `Q3_K`, not `Q3_K_M`. Small budgets are architecture-dependent.

| Quant | Size MiB | KLD mean | PPL | HumanEval | HumanEval+ | Empty |
|:--|---:|---:|---:|---:|---:|---:|
| SMSE-2000 | 2004.4 | 0.7444 | 45.346 | 63/164 = 38.41% | 61/164 = 37.20% | 79/164 |
| Q3_K stock | 2065.1 | **0.4867** | **38.883** | **83/164 = 50.61%** | **82/164 = 50.00%** | 75/164 |

Paired `McNemar`: `Q3_K` wins `HE`,`HE+`, `SIGNIFICANT`; `HE p=0.0012`, `HE+ p=0.0005`; `empty p=.5847`, `noise`. Verdict `2/3`, don't average. `Q3_K` `PPL` + `KLD`, HumanEval + HumanEval+ + empties better in this run; output +61 MiB. No `SMSE` vs `Gnom` HumanEval claim. Architecture-dependent `MiMo` contrasts: `MiMo-4500-SMSE` +25pp vs SMAPE; `MiMo-4500-SMAPE` lava; `MiMo-4500-SMSE` Q3_K_M +60 vs Q3 at equal weight; `MiMo-5100-SMSE` +1.2 noise; `SRMSE`; `MiMo-6500`.
