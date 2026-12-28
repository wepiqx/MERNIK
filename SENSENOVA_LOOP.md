# SenseNova-Loop 9B — MERNIK 5300 field notes

Set `MERNIK_DATA_ROOT` and `MERNIK_MIXED_ROOT` to the roots containing the
model, calibration, and reference files used by the examples. Build logs and
allocation dumps are shown under `run-output/`.

Date: 2026-11-01  
Scope: first MERNIK build of `SenseNova-Loop-9B-Preview`, the looping/MTP
observations, and the exact allocation that was used. This is a field note,
not a certified benchmark. Numbers are measured or user-reported as marked.

## TL;DR

- Built `SenseNova-Loop-9B-Preview-MERNIK-5300.gguf` at **5309 MiB / 4.83 BPW**
  from the F32 GGUF with a Gnom v5 `ling_moe` netpred and a calibration-v6
  imatrix computed on Q4_K_M.
- On a Three.js "elephant rehabilitation habitat" task the build is **clean at
  temp 1.0 without MTP** and produced a detailed isometric voxel scene with
  labels and dimensions. User's qualitative judgment: better than Ling-3.0-tiny and much
  better than Qwen3.5-9B, Ornith-1.5-9B, and the Qwen3.5 finetunes tried on the
  same task (n=1, not a benchmark).
- The generic **Q4_K_M loops** on the same task even at temp 1.0 / 0.6 across
  many sampler settings, **with and without MTP**. The MERNIK 5300 build does
  **not** loop at temp 1.0 without MTP, but still loops at temp 0.6 and with
  MTP.
- **SSMF32 variant (48 SSM gates F32) is clean at low and high temp, with and
  without MTP.** The MTP Three.js run rendered a coherent voxel habitat on the
  first try; the elephant is abstract, but the geometry is not broken. This is
  the first build with no loop on the MTP path. Caveat: the 5300 target
  rebalanced the tail (§4.1), so a clean twin at 5324 is still needed to
  isolate the pin.
- **MTP is not the root cause; it is a stress test.** With
  `--spec-type draft-mtp --spec-draft-n-max 2` at temp 1.0 the base MERNIK
  build repeats the same planning text, but Q4_K_M loops even without MTP.
  The working interpretation is that MTP exposes remaining allocation error,
  not that MTP itself is broken.
- The F32 source is **not obviously corrupted**: a 30-tensor audit across all
  tensor classes matches HF after the converter's intentional transforms.
- Working conclusion: the base loop is **allocation-sensitive**, not "all
  quantization is bad". The SSMF32 build removes the loop behaviorally; the
  next question is attribution, not symptom.

## 1. Architecture and why this model matters

`SenseNova-Loop-9B-Preview` is not a plain Qwen3.5 finetune:

- 8 shards, F32 source; **8.957B text + 0.456B vision + 0.2433B MTP**.
- 32 physical layers, loop settings `start=4, end=28, counts=[2]`.
- Runtime plan: **56 virtual blocks** + 1 MTP block = `block_count 57`.
- 24 linear-attention blocks and 8 full-attention blocks.
- mHC (multi-head residual) routers on 24 blocks (`start=4, end=28`),
  2 streams; per-sublayer `mhc_attn` and `mhc_ffn`.
- The loop is stored once and aliased at runtime; the GGUF contains
  `blk.0..27` and `blk.52..55` (physical layers 28-31), plus MTP `blk.56`.
- The vision tower (333 tensors) is dropped for the text-only build.
- MTP source is BF16, 15 tensors; it is stored as `blk.56.*` and exported by
  the fork converter by default.

This geometry matters for quantization: a generic Q4_K_M recipe does not know
which blocks are the loop tail, which are post-loop, or that mHC is a precision
sensitive router. MERNIK's allocator can see the virtual blocks and the tissue
classes, so it can move bits to the tail.

## 2. Artifacts

| Artifact | Path | Size | Notes |
|---|---|---:|---|
| F32 GGUF | `${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-F32.gguf` | 36.8 GB | 538 tensors, `block_count 57`, `nextn_predict_layers 1` |
| Q4_K_M smoke | `${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-Q4_K_M.gguf` | 5,766,728,640 B / 5.00 BPW | generic recipe; loops on the task |
| imatrix | `${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-imatrix.gguf` | 10,307,840 B | calibration v6, Q4_K_M proxy, 248 tensors |
| MERNIK 5300 | `${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-MERNIK-5300.gguf` | 5,566,467,296 B / 5309 MiB / 4.83 BPW | target was 5300 MiB; +9 MiB metadata/alignment |
| MERNIK 5300 SSMF32 | `${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-MERNIK-5300-SSMF32.gguf` | 5,568,302,304 B / 5310 MiB / 4.83 BPW | 48 `ssm_alpha`/`ssm_beta` pinned F32; 328 F32 tensors |
| Gnom artifact | `gnom/artifacts/gnom_kfold_v5_2026-10-31.safetensors` | 1,375,664 B | v5, 15 nets |
| Features | `gnom/features/sensenova_loop_2026-11-01.npz` | 248 tensors × 18 | `n_layers=56` |
| Netpred | `gnom/models/netpred_sensenova_v5_lingmoe.json` | 128 keys | chosen for the build |
| Netpred alt | `gnom/models/netpred_sensenova_v5_rl9b.json` | 128 keys | stronger family, not built |
| Calibration | `${MERNIK_DATA_ROOT}/Downloads/Ling-3.0-tiny-calibration-v6.txt` | 1,200,501 B | 7,395 lines, EN/ZH scientific text |

Logs and dumps:

- `run-output/sensenova_5300_build.log`
- `run-output/sensenova-5300-lingmoe-mhcf32-build.json`
- `run-output/sensenova-5300-lingmoe-mhcf32.log`
- `run-output/sensenova-5300-lingmoe.log`
- `run-output/sensenova-5300-rl9b.json`
- `run-output/sensenova_imatrix.log`

## 3. Build recipe

### 3.1 Fork and binary

The stock llama.cpp cannot load `sensenova_loop`:

```
llama_model_quantize: failed to quantize: unknown model architecture: 'sensenova_loop'
```

Use the CUDA fork:

```
~/llama.cpp-sensenova-loop
```

and always point MERNIK at its quantizer:

```
export LLAMA_QUANTIZE=~/llama.cpp-sensenova-loop/build/bin/llama-quantize
```

This env is required by `main.py`, `gnom/build_features.py`, and
`gnom/predict_net.py`. Without it they call the stock
`~/llama.cpp/build/bin/llama-quantize` and fail.

`llama-imatrix` was built explicitly:

```
cmake --build ~/llama.cpp-sensenova-loop/build \
  --target llama-imatrix -j$(nproc)
```

### 3.2 F32 conversion

The fork converter exports MTP by default (`supports_mtp_export`); use the
torch venv because the `opencode-env` HuggingFace stack is broken for
conversion:

```
~/.venvs/ar/bin/python \
  ~/llama.cpp-sensenova-loop/convert_hf_to_gguf.py \
  ${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview \
  --outfile ${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-F32.gguf \
  --outtype f32
```

The F32 file is 36.8 GB and does not fit the 8 GB GTX 1070; inference needs
partial offload, and an F32 imatrix is impractical on this box.

### 3.3 Q4_K_M smoke

```
~/llama.cpp-sensenova-loop/build/bin/llama-quantize \
  ${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-F32.gguf \
  ${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-Q4_K_M.gguf \
  Q4_K_M
```

Q4_K_M kept mHC F32 through the fork's arch fallback because it has no explicit
`--tensor-type` rules. It loads and generates in the fork (`llama-cli`), but it
loops on the test task (see §5).

### 3.4 imatrix

Computed on **Q4_K_M**, not F32: the F32 model is 36.8 GB and the imatrix pass
would be CPU-bound for hours. The tensor names are identical; activations are
a proxy.

```
~/llama.cpp-sensenova-loop/build/bin/llama-imatrix \
  -m ${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-Q4_K_M.gguf \
  -f ${MERNIK_DATA_ROOT}/Downloads/Ling-3.0-tiny-calibration-v6.txt \
  -o ${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-imatrix.gguf \
  --output-format gguf --no-ppl \
  -c 512 -b 512 -ub 512 -ngl 99
```

Verified: 581 chunks × 512 = **297,472 tokens** in the per-tensor counts;
248 base tensors; `imatrix.datasets` points at calibration v6. Metadata
`imatrix.chunk_count` reads 1162 (2×581), which looks like a doubled counter;
the counts confirm the full corpus was processed.

Caveats:

- The imatrix excludes `mhc_*` and 1D tensors (`ssm_a`, `ssm_dt`,
  `ssm_conv1d`, norms). Gnom therefore predicts 128 tied-group keys and skips
  176 units.
- The run logged 468 `no preceding-layer tensor` warnings (loop/hybrid
  aliasing); they did not prevent the per-tensor sums.
- No `--nextn`: MTP tensors are ignored by the imatrix.

### 3.5 Gnom features and netpred

```
export LLAMA_QUANTIZE=~/llama.cpp-sensenova-loop/build/bin/llama-quantize

${MERNIK_DATA_ROOT}/opencode-env/bin/python gnom/build_features.py \
  --model ${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-F32.gguf \
  --imatrix ${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-imatrix.gguf \
  --out gnom/features/sensenova_loop_2026-11-01.npz

${MERNIK_DATA_ROOT}/opencode-env/bin/python gnom/predict_net.py \
  --artifact gnom/artifacts/gnom_kfold_v5_2026-10-31.safetensors \
  --family ling_moe \
  --features gnom/features/sensenova_loop_2026-11-01.npz \
  --model ${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-F32.gguf \
  --imatrix ${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-imatrix.gguf \
  --out gnom/models/netpred_sensenova_v5_lingmoe.json
```

The `rl9b` alternative was generated the same way with `--family rl9b`.
Both produce 128 keys (tied groups), `skipped=176`, 15-net ensemble.
`ling_moe` was chosen for the build because SenseNova is a hybrid; `rl9b` has
the stronger OOF family (0.489 vs 0.134) but is dense.

### 3.6 Dry run

```
${MERNIK_DATA_ROOT}/opencode-env/bin/python main.py \
  --model ${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-F32.gguf \
  --imatrix ${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-imatrix.gguf \
  --size 5300 \
  --utility gnom \
  --netpred gnom/models/netpred_sensenova_v5_lingmoe.json \
  --dump-alloc run-output/sensenova-5300-lingmoe-mhcf32.json
```

Dry run prints the class × tier table and the quantizer preflight. It does not
write a model.

### 3.7 Build

```
${MERNIK_DATA_ROOT}/opencode-env/bin/python main.py \
  --model ${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-F32.gguf \
  --imatrix ${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-imatrix.gguf \
  --size 5300 \
  --utility gnom \
  --netpred gnom/models/netpred_sensenova_v5_lingmoe.json \
  --output ${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-MERNIK-5300.gguf \
  --dump-alloc run-output/sensenova-5300-lingmoe-mhcf32-build.json \
  --run
```

Build log ends with:

```
Done: ${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-MERNIK-5300.gguf (5309 MiB)
Done!
```

The actual output is 538 tensors; type counts match the dry run exactly
(§4). It is 9 MiB over the 5300 target.

### 3.8 mHC precision fix

The fork keeps mHC F32 via `src/llama-quant.cpp:516`:

```cpp
arch == LLM_ARCH_SENSENOVA_LOOP && name.find("mhc_") != std::string::npos
```

But an explicit `--tensor-type` match bypasses that arch fallback. MERNIK's
generated rules were assigning the 48 `mhc_attn/mhc_ffn.weight` tensors to
Q4_K. The fix in `constants.py`:

```python
FORCE_F32_TYPES = {"ssm_conv1d", "mhc_attn", "mhc_ffn", "ssm_alpha", "ssm_beta"}
...
"mhc_attn": "norms",
"mhc_ffn": "norms",
```

The original 5300 build command contains no mHC `--tensor-type` rule, so the
fork's arch fallback writes them F32. Cost: ~12.6 MiB. This fix is required
for the explicit-rule path; Q4_K_M did not need it because it has no explicit
rules. The 2026-11-02 SSMF32 build *does* contain explicit F32 rules for
mHC/ssm_conv1d/ssm_alpha/ssm_beta — `config_generator.py` now emits them for
rank-2 forced types, otherwise the binary's mixture logic overwrites the F32
assignment. Precision is still F32; no behavior change is expected.

Note: **mHC is F32 in both Q4_K_M and MERNIK 5300**. The mHC pin is not the
reason the MERNIK build stopped looping; the difference is the rest of the
allocation (§4).

### 3.9 SSMF32 build

```
${MERNIK_DATA_ROOT}/opencode-env/bin/python main.py \
  --model ${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-F32.gguf \
  --imatrix ${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-imatrix.gguf \
  --size 5300 \
  --utility gnom \
  --netpred gnom/models/netpred_sensenova_v5_lingmoe.json \
  --output ${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-MERNIK-5300-SSMF32.gguf \
  --dump-alloc run-output/sensenova-5300-ssmf32-build.json \
  --run
```

Result: 5,568,302,304 B / **5310 MiB** / 4.83 BPW; 538 tensors; 328 F32.
All 48 `ssm_alpha`/`ssm_beta` are F32. The 5300 target forced the rebalance
described in §4.1.

## 4. Allocation

### 4.1 Counts

| Type | Q4_K_M | MERNIK 5300 | MERNIK 5300 SSMF32 |
|---|---:|---:|---:|
| Q4_K | 225 | 246 | 198 |
| Q5_K | 0 | 4 | 7 |
| Q6_K | 33 | 7 | 4 |
| Q8_0 | 0 | 1 | 1 |
| F32 | 280 | 280 | 328 |
| **Total** | **538** | **538** | **538** |

MERNIK 5300 real geometry from the dry run:

- Q4_K: 246 tensors / 3598.9 MiB
- Q5_K: 4 / 1399.8 MiB
- Q6_K: 7 / 249.4 MiB
- Q8_0: 1 / 34.0 MiB
- F32: 280 / 16.1 MiB

Class × tier (final dry run):

```
attn_proj    Q4_K×60
embd         Q5_K×2
ffn_down     Q4_K×56 Q6_K×1
ffn_gate_up  Q4_K×58 Q5_K×2 Q6_K×6
gate         Q4_K×72
mtp          Q8_0×4
norms        F32×229
ssm_params   F32×48
```

Preflight mismatches were only three 1D MTP norms:
`blk.56.nextn.hnorm.weight`, `blk.56.nextn.enorm.weight`,
`blk.56.nextn.shared_head_norm.weight` — assigned Q8_0, written F32. Harmless;
do not use `--strict-preflight` for this model.

SSMF32 variant real geometry (dry run): Q4_K 198 / 3613.5 MiB, Q5_K 7 /
1454.8 MiB, Q6_K 4 / 157.5 MiB, Q8_0 1 / 34.0 MiB, F32 328 / 40.1 MiB.

**Important confound at target 5300.** Pinning 48 gates F32 costs +20.6 MiB;
to stay at 5300 the allocator rebalanced the rest:

- `blk.27.ffn_gate/up`: Q5_K → **Q4_K** (the last looped FFN, one of the
  base-loop fixes)
- `blk.26.ssm_out`: Q6_K → **Q5_K**
- `blk.18.ssm_out`: Q4_K → Q5_K
- `blk.54.ffn_down`: Q4_K → Q5_K
- `blk.54.ffn_gate/up`: Q6_K → Q5_K

So the 5300 SSMF32 build is **not** "old 5300 allocation + pins"; it paid for
the pins by giving up the `blk.27` tail. A clean twin at `--size 5324` keeps
`blk.27` at Q5_K and `blk.54` at Q6_K, but moves `blk.26.ssm_out` to Q5_K.
Interpret a behavior change on the 5300 SSMF32 build with that in mind.

### 4.2 What changed vs Q4_K_M

**More precise in MERNIK 5300**

- `blk.26.ssm_out.weight`: Q4_K → **Q6_K**
- `blk.27.ffn_gate.weight`, `blk.27.ffn_up.weight`: Q4_K → **Q5_K**
- `blk.52/53/54.ffn_gate.weight`, `blk.52/53/54.ffn_up.weight`: Q4_K → **Q6_K**
- `blk.56.nextn.eh_proj.weight`: Q4_K → **Q8_0**
- `token_embd.weight`: Q4_K → **Q5_K**

**Less precise in MERNIK 5300**

- 32 tensors Q6_K → Q4_K:
  - `attn_qkv`: blocks 0, 1, 2, 6, 9, 12, 18, 21, 24, 52, 53, 54
  - `ffn_down`: blocks 0, 1, 2, 3, 4, 5, 6, 9, 12, 15, 18, 21, 24, 27, 54
  - `attn_v`: blocks 3, 15, 27, 55, 56
- `output.weight`: Q6_K → **Q5_K**

The net is **lower** BPW (4.83 vs 5.00) yet the model is clean at temp 1.0 and
Q4_K_M is not. This is the strongest evidence that the base loop is
allocation-sensitive, not a simple "more bits = better" story.

### 4.3 Tail hypothesis

The virtual block mapping is:

- `blk.26` = penultimate physical layer inside the loop (4..27)
- `blk.27` = last physical layer inside the loop
- `blk.52–54` = post-loop physical layers 28–30
- `blk.55` = physical layer 31 (last full-attention block)
- `blk.56` = MTP

The upgrades cluster exactly at the **loop tail and the post-loop output
path**: `blk.26.ssm_out`, `blk.27` FFN, `blk.52–54` FFN. The downgrades are
mostly mid-loop `attn_qkv` / `ffn_down`, which did not reintroduce the loop.
Candidate causal tensors, in order of suspicion:

1. `blk.26.ssm_out` (Q6_K) — the last linear-attention output inside the loop.
2. `blk.27.ffn_gate/up` (Q5_K) — the last looped FFN.
3. `blk.52–54.ffn_gate/up` (Q6_K) — the first FFN layers after the loop.
4. `token_embd` (Q5_K) — huge tensor, could matter, but `output` went down.
5. `blk.56.nextn.eh_proj` (Q8_0) — only affects the MTP path; it went up, so
   it is unlikely to be the base-loop cause.

MTP-path allocation suspects are different: `blk.55.attn_v` and
`blk.56.attn_v` were **Q6_K in Q4_K_M** and are **Q4_K in MERNIK 5300**.
`blk.56.nextn.eh_proj` went the other way (Q4_K → Q8_0). If the MTP loop is
allocation, not MTP, `blk.56.attn_v` is the cleanest single-variable suspect;
`blk.55.attn_v` is the second.

This is a correlation from one prompt. It is not yet a causal ablation.

### 4.4 Small-tensor audit: the 48 unprotected SSM gates

Scanning the F32 source by element count: 538 tensors total, **328 are
≤ 1 MiB in F32**. Of those, 280 are already F32 in the final build. The
remaining 48 are the only sub-MiB tensors that are still quantized:

| group | count | shape | F32 each | current | total F32 | total current |
|---|---:|---|---:|---:|---:|---:|
| `ssm_alpha.weight` | 24 | 4096×32 | 0.500 MiB | Q4_K | 12.0 MiB | 1.69 MiB |
| `ssm_beta.weight` | 24 | 4096×32 | 0.500 MiB | Q4_K | 12.0 MiB | 1.69 MiB |

They are the gating projections of the 24 SSM (linear-attention) layers.
`ssm_a`, `ssm_dt.bias` and `ssm_conv1d` are already F32; `ssm_alpha` /
`ssm_beta` are the missing high-precision part of the same control path.

Cost to pin all 48, outside the budget:

| tier | total | delta vs Q4_K |
|---|---:|---:|
| Q6_K | 4.92 MiB | +1.55 MiB |
| Q8_0 | 6.38 MiB | +3.00 MiB |
| F16 | 12.00 MiB | +8.63 MiB |
| F32 | 24.00 MiB | +20.63 MiB |

The size boundary is sharp: there are **no non-F32 tensors between 1 and
16 MiB**. The next smallest quantized tensors are the 18 `attn_k` / `attn_v`
of the full-attention layers, 16 MiB F32 each (2.25 MiB at Q4_K); then
`attn_output` at 64 MiB F32.

This matters because the allocator groups `ssm_alpha` / `ssm_beta` into the
`gate` class with the much larger `attn_gate` tensors, and the 5300 budget
left only ~1.9 MiB of slack. Pinning the 48 small gates is cheap insurance
and a direct allocation test: they sit inside the recurrent path whose state
the loop reuses.

**Implemented 2026-11-02**: `FORCE_F32_TYPES` now includes `ssm_alpha` and
`ssm_beta`, and `config_generator.py` emits explicit F32 rules for rank-2
forced types (otherwise the binary's mixture logic overwrites the F32
assignment). The SSMF32 build has all 48 at F32 and 328 F32 tensors total.
See §4.1 for the rebalance this caused at target 5300.

**The binary does not pin these on its own.** In
`~/llama.cpp-sensenova-loop/src/llama-quant.cpp` (fork `fad174e`),
`llama_tensor_get_type_impl` special-cases only `ssm_conv1d` to F32
(`:488`); mHC is protected by the arch fallback (`:516`), not by a general
rank-2 rule. `ssm_alpha` / `ssm_beta` are rank-2, end in `.weight`, and are not
excluded by `tensor_allows_quantization` (`:302`), so they fall through to the
class mixture. The GLM5-NEXT block has its own `ssm_beta` exclusion, but that
is arch-specific and does not apply to `sensenova_loop`. This is why the
explicit `--tensor-type` rules are load-bearing, and why a 1D-only F32
protection story misses them.

## 5. Observed behavior

### 5.1 Temperature / MTP matrix

| Build | temp 0 | temp 0.6 | temp 1.0 | MTP at temp 1.0 |
|---|---|---|---|---|
| Q4_K_M | not usable | loops | loops | **loops** |
| MERNIK 5300 | not usable | loops | **clean** (no MTP) | **loops** |
| MERNIK 5300 SSMF32 | not tested | **clean** | **clean** | **clean** |

Notes:

- **Do not use temp 0 for this model.** The user reports it is not usable, and
  temp 0 was removed from the test plan.
- Q4_K_M loops on the same task at temp 1.0 and 0.6 across many sampler
  settings, **with and without MTP**; the same repetition keeps coming back.
- MERNIK 5300 is clean at temp 1.0 without MTP but still loops at 0.6. The
  allocation moved the stability boundary; it did not make low-temperature
  sampling safe.
- MTP with `--spec-type draft-mtp --spec-draft-n-max 2` at temp 1.0 loops on
  the base MERNIK build that is clean with MTP off.
- **SSMF32 (48 `ssm_alpha`/`ssm_beta` pinned F32) is clean at 0.6 and 1.0,
  with and without MTP, per user report.** The MTP Three.js run is described
  in §5.5. This is behavioral evidence that the remaining MTP loop was an
  allocation problem, but the 5300 rebalance (§4.1) means it is not yet a
  clean one-variable attribution to the SSM pins.
- Q4_K_M with MTP also loops. Combined with Q4_K_M looping without MTP, this
  says **MTP is not the root cause: the allocation is**. MTP is a stressor
  that exposes the remaining margin. The base MERNIK 5300 is clean only on the
  base path at temp 1.0; SSMF32 removes that limitation behaviorally.

### 5.2 Loop character

The loop is **semantic**, not token-level "aaaa":

> The user wants me to create a self-contained HTML file with Three.js that
> shows an elephant rehabilitation habitat. ...
>
> Let me think about the overall scene layout in more detail:
> ...
> The elephant will be built from 1x1x1 blocks.

The model repeats the same planning block, including the same layout decisions
and the same phrases, rather than degenerating into a single repeated token.
This matters: it looks like the model re-enters the same plan, not like a
sampler stuck on one token.

### 5.3 The Three.js task

The task (as restated in the model's own reasoning):

> Create a self-contained HTML file with Three.js that shows an elephant
> rehabilitation habitat: a broad sheltered yard connecting water, shade, and
> feeding areas through accessible paths; scale and movement clearance for an
> elephant 3-4 m at the shoulder; 3D voxel model built from visible cubic
> blocks with clear depth and readable silhouettes.

The MERNIK 5300 output is an isometric voxel scene with:

- Yard `120 m × 80 m`
- Water pool `10 m × 7 m`
- Shade roof `16 m × 10 m`
- Feeding zone `16 m × 10 m`
- Elephant `~3.5 m` shoulder height
- Minimum clearance `5 m`
- Block size `1 m` voxels
- Labels and legend, perimeter fence, gate, trees, paths, elephant

The user's qualitative comparison on this task: better than Ling-3.0-tiny and
much better than Qwen3.5-9B, Ornith-1.5-9B, and the Qwen3.5 finetunes tried.
This is a user judgment at n=1, not a benchmark. No PPL or KLD has been run on
this build yet.

### 5.4 Clean temp-1.0, no-MTP trace

For contrast, the same MERNIK 5300 build at temp 1.0 with MTP **off** does not
loop. The trace is continuous and coherent: it restates the task, plans the
layout, inspects the available Three.js skill, and keeps going. It is not an
abrupt cut and it does not repeat the same block.

Task text:

> Please create one self-contained HTML file with Three.js from cdnjs showing
> an elephant rehabilitation habitat.
>
> A broad sheltered yard connects water, shade, and feeding areas through
> accessible paths. Use the elephant's scale and movement clearance to guide
> the layout around the structures.
>
> Render it as a deliberate 3D voxel model built from visible cubic blocks,
> with clear depth, readable silhouettes, and solid spatial relationships.

Representative excerpt (the trace continues beyond this):

> The user wants me to create a self-contained HTML file with Three.js from
> cdnjs that shows an elephant rehabilitation habitat. ...
>
> Elephant scale: Elephants are large animals (3-4 meters tall at shoulder,
> 7-8 meters long). Movement clearance should be generous.
>
> I'm thinking through the 3D voxel approach using InstancedMesh for
> performance ...
>
> `$ ls ~/threejs-interaction/`
> `SKILL.md`
>
> Let me create the HTML file ... I'll build a comprehensive Three.js scene ...

This is the same task on which the MTP trace repeats the planning block. The
difference is the MTP path, not the prompt.

### 5.5 SSMF32: loop gone, including MTP

Build: `${MERNIK_DATA_ROOT}/assets/models/SenseNova-Loop-9B-Preview-MERNIK-5300-SSMF32.gguf`
(5,568,302,304 B / **5310 MiB** / 4.83 BPW; 328 F32 tensors; all 48
`ssm_alpha`/`ssm_beta` verified F32).

User report: **no looping at low or high temp, with MTP and without MTP**.
The MTP Three.js run was clean on the first attempt:

- isometric voxel habitat; geometry aligned, not skewed/angled like the
  previous run;
- perimeter wall, water pool, shelter, shade grove, feeding area, paths,
  legend, scale note, and controls all present and readable;
- the elephant is abstract / not recognizable, and two trees sit outside the
  perimeter, but the scene is spatially coherent;
- code rendered without a repetition loop or broken geometry.

This is the strongest behavioral evidence so far that the remaining loop was
an allocation problem, not an MTP problem. Attribution caveat: the 5300 target
rebalanced `blk.27.ffn_gate/up` Q5_K→Q4_K and `blk.26.ssm_out` Q6_K→Q5_K
(§4.1), so this run does not isolate the 48 F32 SSM pins. A clean twin at
`--size 5324` is the one-variable test.

## 6. Integrity checks

The F32 file was audited on a sample of 30 tensors across all classes,
including loop-tail blocks, mHC, MTP, SSM, full attention, and FFN. The
comparison used HF safetensors via `safetensors` and the F32 GGUF via
`gguf.GGUFReader`, after applying the converter's intentional transforms:

- RMSNorm: GGUF = HF + 1 (except `linear_attn.norm`, which is direct)
- `A_log`: GGUF = -exp(HF), then V-head reorder; multisets match to 7.5e-9
- `dt_bias`: renamed to `dt_proj.bias`, V-head reorder; multiset exact
- `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`:
  V-head reorder; multisets exact (up to 33.5M elements checked)
- FFN, full-attention q/k/v/output, mHC: exact byte equality
- MTP: BF16 → F32 exact; `mtp.fc` exact
- MTP prefix norms: +1, exact

Conclusion from the sample: the F32 GGUF is faithful to the HF source under
the converter's documented transforms, not "slightly corrupted". This is not a
full-file hash audit; a full 36.8 GB pass is still pending.

mHC is F32 in both Q4_K_M and MERNIK 5300 (verified from GGUF headers). The
pin did not differentiate the two builds, but it is still required for
MERNIK's explicit-rule path.

## 7. Interpretation

What is established:

- The base loop is **allocation-sensitive**. A lower-BPW MERNIK build is clean
  at temp 1.0 where a higher-BPW Q4_K_M loops.
- MTP is not a separate root cause. Q4_K_M loops without MTP, so allocation is
  already causal; MTP at temp 1.0 exposes remaining allocation sensitivity.
  The base MERNIK build is clean on the base path but not under the MTP
  compute path.
- **SSMF32 removes the loop behaviorally at low/high temp and with/without
  MTP** (user report). The MTP Three.js run rendered a coherent scene on the
  first attempt; the previous run was angled.
- The temp-1.0 no-MTP trace is continuous and coherent; the base-5300 MTP
  trace repeats the same planning block, while SSMF32's MTP run does not.
- mHC precision is not the differentiator; both builds have F32 mHC.
- Raw precision is not the differentiator; MERNIK is 4.83 BPW vs Q4_K_M 5.00.
- Mid-loop attention/ffn_down downgrades did not reintroduce the loop.
- `output` Q6_K → Q5_K did not reintroduce the loop.

What is hypothesis, not proof:

- The causal change is the SSM gates, the loop-tail / post-loop FFN, and
  `blk.26.ssm_out` upgrades. SSMF32 makes the SSM gates the leading candidate,
  but the 5300 rebalance means this is not isolated. Needs one-variable
  ablations, starting with the clean 5324 twin.
- The MTP loop was caused by remaining allocation weakness under the MTP
  compute path. SSMF32 supports this. Earlier MTP-specific suspects
  (`blk.55.attn_v`, `blk.56.attn_v`, `blk.56.nextn.eh_proj`) are now less
  likely to be the sole cause, because SSMF32 kept their types unchanged from
  the base 5300 build and still fixed MTP. The draft head and speculative
  acceptance are not required as root-cause mechanisms.
- The model is generally better than the listed models on spatial tasks. This
  is one task and one user judgment.

What this does **not** prove:

- That the model is benchmark-superior to Ling/Qwen/Ornith.
- That temp 0 is safe (it is not).
- That the base 5300's MTP path is safe (it loops); SSMF32 is clean, but the
  SSM pin is not isolated from the 5300 tail rebalance.
- That the 48 SSM pins alone are sufficient. The clean 5324 twin is the test.
- That the full 36.8 GB F32 file is bit-perfect (sample audit only).

### Why this is interesting

The loop is a sensitive probe of residual quantization error. A build can be
clean on the base path and still have a thin margin that the MTP compute path
consumes. That makes "clean at temp 1.0" insufficient certification for a
looping architecture: if MTP is shipped, the certification must include MTP.
It also means the allocator's target is not "lowest BPW" but "enough margin
for every execution path". The 5300 build found a base-path fix; SSMF32 appears
to buy the MTP margin, and the remaining question is whether the 48 F32 SSM
gates, the tail upgrades, or both did it. That is a clean-twin question, not a
new hunt.

## 8. Next experiments

Priority order, all at temp 1.0 unless stated, MTP off unless stated. Use the
same prompt and seed; save the prompt verbatim this time. The SSMF32 result
makes the clean-twin attribution test (§8.2 item 9) the first experiment;
base ablations A–D now explain the mechanism rather than search for a working
build.

### 8.1 Base quantization isolation

1. **F32 vs Q4_K_M vs MERNIK 5300**, temp 1.0, same prompt, MTP off.
   F32 is 36.8 GB on an 8 GB card; use partial offload and a short generation.
   This answers: does the F32 original loop, or is the loop quantization-born?
2. **Ablation A**: Q4_K_M + `blk.26.ssm_out` Q6_K only.
3. **Ablation B**: A + `blk.27.ffn_gate/up` Q5_K.
4. **Ablation C**: B + `blk.52–54.ffn_gate/up` Q6_K.
5. **Ablation D**: C + `token_embd` Q5_K.
6. Current 5300 = D + MTP `eh_proj` Q8_0 (and `output` Q5_K).

Each rebuild is ~5.3 GB and CPU-bound; disk is now ~10–11 GB free after the
SSMF32 build, so one more variant fits without deleting something. Q4_K_M is
the natural delete candidate after the F32 audit, but keep it until the A/B is
done.

### 8.2 MTP as an allocation stress test

1. Q4_K_M and current 5300, MTP on vs off, temp 1.0, same seed. Q4_K_M with
   MTP loops; use it as the low-quality control, not as proof that MTP is
   broken.
2. Current 5300, MTP on vs off, temp 1.0, same seed. Confirm the loop is
   reproducible.
3. Run allocation ablations A–D (§8.1) **under MTP at temp 1.0**. The goal is
   an allocation that is clean on both paths, not just the base path.
4. `--spec-draft-n-max 1` vs `2`.
5. `nextn.eh_proj` Q8_0 vs Q4_K vs F32 (MTP source is BF16).
6. Check whether the loop is in the draft tokens or the accepted output
   (log acceptance / draft counts if the runtime exposes them).
7. **MTP-specific allocation ablation** (lower priority after SSMF32): MERNIK
   5300 with `blk.56.attn_v` restored to Q6_K (then separately
   `blk.55.attn_v`). Q4_K_M had both at Q6_K, the base 5300 has both at Q4_K,
   and SSMF32 did not change them, so this is no longer the leading suspect.
8. **Pin the 48 SSM gates** — build DONE (`...-5300-SSMF32.gguf`, 5310 MiB,
   all 48 F32). **Result: clean at low/high temp, with and without MTP**
   (user report; §5.5). This is the first build with no loop on the MTP path.
   These are the only sub-MiB tensors still at Q4_K (§4.4). Remember the 5300
   rebalance (§4.1) before attributing the result to the pins.
9. **Clean-twin attribution test**: build `--size 5324` with the same 48 F32
   gates. The dry run preserves `blk.27.ffn_gate/up` Q5_K and
   `blk.54.ffn_gate/up` Q6_K; only `blk.26.ssm_out` moves to Q5_K. Test MTP at
   temp 1.0. This separates "SSM pins" from "tail rebalance".
10. Try temp 1.1 with MTP on the base 5300; if the loop disappears there, it
    is a sampling-boundary interaction, not a broken draft head.

Prior FrogNano data: the MTP path cost 2–4 tasks on both files; speculative
decoding is not perfectly lossless in this setup. But the base Q4_K_M loop
without MTP means MTP is not the primary cause here; it is the extra stress
that the current allocation cannot absorb.

### 8.3 Temperature window

On the base 5300, 0.6 loops and 1.0 is clean with MTP off; the boundary is
somewhere between. SSMF32 is clean at both 0.6 and 1.0, so its boundary is
lower or absent. If the low-temp edge matters, test 0.4 / 0.5 on SSMF32 and
0.8 / 0.9 / 1.1 for the upper window. Do not test temp 0.

### 8.4 Metrics

- PPL on `wiki.test.raw` is still unmeasured for this build.
- KLD is blocked: vocab 248,320 × 2,048 tokens × 4 B ≈ **75.5 GB** per ref
  logits. The candidate `ref_ornithbf16_wiki.dat` is 73.6 GB; deleting it needs
  user approval. A smaller corpus or a different reference is the alternative.

## 9. Provenance and repo state

- Build dates: 2026-11-01 (base 5300); 2026-11-02 (SSMF32).
- Fork: `~/llama.cpp-sensenova-loop`, build `fad174e`.
- Build log final lines: `Done: ...MERNIK-5300.gguf (5309 MiB)`; SSMF32
  `Done: ...MERNIK-5300-SSMF32.gguf (5310 MiB)`.
- No SHA256 has been stamped yet. Compute `sha256sum` for both builds and the
  F32/Q4_K_M artifacts before upload; a quant build has no protocol sidecar.
- Local git status at the time of writing: `README.md`, `constants.py`,
  `config_generator.py` modified; `scripts/alpha_calibrate.py`,
  `scripts/alpha_lomo.py` untracked; this file new. `gnom/` is gitignored.
- AGENTS.md is abandoned by operator instruction; do not add entries there.

## 10. Ledger

- 2026-11-01: F32 converted; Q4_K_M smoke built and loaded; imatrix computed
  on Q4_K_M with calibration v6; Gnom features and two netpreds generated;
  dry runs for `ling_moe` and `rl9b`; mHC explicit-rule bug found and pinned
  F32; MERNIK 5300 built (5309 MiB, 4.83 BPW).
- 2026-11-01: Q4_K_M loops on the Three.js task at temp 1.0/0.6, **with and
  without MTP**; MERNIK 5300 clean at temp 1.0 without MTP, loops at 0.6 and
  with MTP (`draft-mtp n-max 2`). Working interpretation: MTP is a stressor,
  allocation is the root cause.
- 2026-11-01: clean temp-1.0 no-MTP MERNIK trace captured: continuous planning,
  no repeated block; contrast with the MTP repetition.
- 2026-11-01: F32 sample audit passed; mHC F32 confirmed in both builds;
  distribution diff recorded above.
- 2026-11-02: small-tensor audit: 48 `ssm_alpha`/`ssm_beta` [4096×32] are the
  only sub-1 MiB non-F32 tensors (0.5 MiB F32 each, Q4_K in both builds);
  pinning all 48 costs +1.55 MiB (Q6_K), +3.0 MiB (Q8_0), +8.63 MiB (F16) or
  +20.6 MiB (F32).
- 2026-11-02: SSMF32 build done: 5,568,302,304 B / 5310 MiB, 328 F32 tensors,
  all 48 gates F32. At target 5300 the allocator rebalanced `blk.27.ffn_gate/up`
  Q5_K→Q4_K and `blk.26.ssm_out` Q6_K→Q5_K; clean twin at `--size 5324`
  keeps `blk.27` Q5_K.
- 2026-11-02: **SSMF32 result: no looping at low/high temp, with and without
  MTP** (user report). First-try MTP Three.js scene rendered with aligned
  geometry, readable perimeter/water/shade/feeding/paths/legend/scale; elephant
  abstract, two trees outside the perimeter. This is the first build clean on
  the MTP path. Attribution still confounded by the 5300 rebalance; clean 5324
  twin is next.
- 2026-11-02: binary note: `llama_tensor_get_type` in the fork's
  `llama-quant.cpp` special-cases only `ssm_conv1d`; mHC is covered by the arch
  fallback, and rank-2 `ssm_alpha`/`ssm_beta` have no special case. The binary
  does not pin the 48 SSM gates; MERNIK's explicit F32 rules do.
