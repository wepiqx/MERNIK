# Ornith 1.5 9B — MERNIK 5300 SSM-F32

Artifact examples use `MERNIK_DATA_ROOT`; set it to the storage root that
contains the model and calibration files. Build logs and allocation dumps
are shown under `run-output/`.

Local build, 2026-11-02. Not published; Ornith stays local. The planned
new HF quant repo is for SenseNova only.

## Model

| | |
|---|---|
| Source | `${MERNIK_DATA_ROOT}/assets/models/Ornith-1.5-9B-BF16.gguf` |
| Architecture | `qwen35` |
| Blocks | 33 (0–32) |
| Tensors | 442 |
| SSM layers | 24 |
| Imatrix | `${MERNIK_DATA_ROOT}/assets/models/Ornith-1.5-Paretrix-imatrix.gguf` |
| Build | `${MERNIK_DATA_ROOT}/assets/models/Ornith-1.5-9B-MERNIK-5300-SSMF32.gguf` |
| Size | 5,567,639,232 B / **5309.7 MiB file**; 5299.25 MiB tensor payload / 4.83 BPW |

## Why the SSM gates are pinned

`Ornith-1.5` has exactly 48 small 2-D tensors outside the usual norm set:
24 × `ssm_alpha.weight` and 24 × `ssm_beta.weight`, shape `[4096, 32]`.
At F32 they are 0.5 MiB each (24 MiB total); the source stores them as BF16, so pinning costs +12 MiB.

The stock qwen35 path does **not** protect them. A stock
`llama-quantize --dry-run ... Q4_K_M` assigns all 48 to `q4_K`:

```text
blk.0.ssm_alpha.weight  [4096, 32]  BF16 -> q4_K
blk.0.ssm_beta.weight   [4096, 32]  BF16 -> q4_K
...
```

`ssm_conv1d` is already F32 by a binary special case, not by a general rule
for small SSM tensors. The old MERNIK-5300-NETPURE build had 48 gates =
42 × Q4_K + 6 × Q8_0 and **zero F32**; it was generated locally and deleted
with permission. It did not obviously break generation, but it left the
gates exposed.

## Small-tensor audit

Method: enumerate every tensor whose F32 footprint is under 8 MiB, then map
it against the stock Q4_K_M dry-run assignment.

- 232 tensors under 8 MiB F32 in total.
- 160 are rank-1 (norms / SSM scalars), all left F32 by the binary.
- 24 are `ssm_conv1d`, all left F32 by the binary.
- 48 are `ssm_alpha` / `ssm_beta`, all quantized to `q4_K` by the stock
  binary — the only small 2-D tensors not protected.
- **No other small 2-D tensor exists in this model.**

Post-build check of the actual GGUF: 442 tensors, 48/48 gates are F32, and
there are zero non-F32 2-D tensors under 8 MiB F32.

## Build

Gnom v5 waterfill, `alpha=2.4`, target 5300 MiB, stock
`~/llama.cpp/build/bin/llama-quantize` (correct binary for
`qwen35`; the SenseNova fork is not needed here).

Actual geometry:

| Type | Tensors | MiB |
|---|---:|---:|
| Q4_K | 164 | 3794.6 |
| Q5_K | 37 | 1216.9 |
| Q8_0 | 8 | 246.5 |
| Q6_K | 1 | 13.1 |
| F32 | 232 | 28.1 |
| **Tensor payload** | **442** | **5299.25** |

The finished GGUF file is 5309.7 MiB; the ~10.5 MiB difference is metadata
and alignment, same as the other MERNIK builds.

Build time: 351 s. Preflight reported only the 7 known `blk.32.*` MTP norm
mismatches (`post_attention_norm`, `nextn.enorm`, `attn_norm`,
`attn_k_norm`, `nextn.hnorm`, `attn_q_norm`, `nextn.shared_head_norm`):
they are 1-D and the binary writes them F32, so the “want Q8_0, got f32”
message is harmless.

Config and logs:

- `${MERNIK_DATA_ROOT}/assets/models/Ornith-1.5-9B-MERNIK-5300-SSMF32-WFGNOMV5.json`
- `run-output/ornith-5300-wf.json` (allocation dump)
- `run-output/ornith-5300-wf.log` (dry run / preflight)
- `run-output/ornith-5300-wf-build.log` (actual build)

The config was generated as `...-WFGNOMV5.gguf`; the finished file was
renamed to the approved `Ornith-1.5-9B-MERNIK-5300-SSMF32.gguf`.

### Waterfill fix

The first waterfill attempt failed with:

```text
Q4 floor 3708 MiB exceeds effective budget 3692 MiB
```

`scripts/waterfill.py` was pinning `output.weight` at Q5_K because it used
the raw tensor type for `EMBD_PIN_TYPES`; the classifier instead reads the
importance-table type, which is `output.weight` and therefore flex. That
double-counted the output/embedding fixed cost by ~666 MiB. The script now
uses the importance table (same rule as the classifier), keeping
`token_embd` fixed at Q5_K and `output` flex at Q4_K. The patch is validated
on Ornith only; it has not yet been regression-tested against Ling
WFGNOMV5.

## Test plan

1. Load the GGUF with stock `llama.cpp`; confirm `qwen35`, 33 blocks, and
   that generation starts.
2. Run the same Three.js/isometric habitat prompt used for the SenseNova
   loop test, at temp 1.0 and 0.6, with MTP on and off.
3. Compare against the remembered old Ornith generations (the old local
   files were deleted). Check for loops, broken geometry, and the
   “camera angled wrong” failure mode seen in the SenseNova baseline.
4. Record the exact command, temp, MTP setting, and result.
5. Optional: PPL on `${MERNIK_DATA_ROOT}/wikitext-2-raw/wiki.test.raw` when the GPU is
   free.

## Status

Build is complete and type-verified. User generation test pending.
