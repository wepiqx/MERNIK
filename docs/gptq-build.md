# GPTQ pipeline: build & usage

Set `MERNIK_DATA_ROOT` to the storage root containing the models, references,
and GPTQ environment before running the examples.

Native llama.cpp-side GPTQ: Gram capture with a patched `llama-imatrix`,
GPTQ compensation in Python (torch), packing into native GGUF payloads
(Q4_K/Q6_K per-column packers; IQ/Q8_0/Q5_K via ggml's own quantizer
through ctypes block-GPTQ). No transformers stack involved — this is what
allows calibration on machines where torch GPTQ stacks cannot run
(e.g. GTX 1070 / sm_61, 8 GB VRAM).

Results and experiment history: `docs/research-notes.md`, section
"GPTQ via llama.cpp-native Gram capture".

## Components & locations

| Component | Location |
|---|---|
| llama.cpp Gram patch (format-patch, 584 lines) | `patches/llama-imatrix-gram-gptq.patch` |
| GPTQ core (group-affine prototype + Hessian error) | `scripts/gptq_core.py` |
| Q4_K quantizer/packer/GPTQ + slice dequant helpers | `scripts/gptq_q4k_spike.py` |
| Q6_K quantizer/packer/GPTQ | `scripts/gptq_q6k.py` |
| ggml block-GPTQ codec (IQ/Q8_0/Q5_K via ctypes) | `scripts/gptq_ggml.py` |
| One-shot surgical apply, Gnom Q4 experts | `scripts/gptq_q4k_apply.py` |
| One-shot surgical apply, dense allocation (Q4/Q6/IQ) | `scripts/gptq_apply_dense.py` |
| Sequential chunk driver (hybrid trajectory) | `scripts/gptq_sequential.py` |
| Held-out evaluation harness | `scripts/gptq_heldout_eval.py` |
| FP-space compensation (deprecated, double rounding) | `scripts/gptq_compensate.py` |
| Append-part merge | `scripts/merge_gram_parts.py` |
| Work dir (grams, hybrids, logs, captures) | `${MERNIK_DATA_ROOT}/assets/models/zaya-gnom-work/` |
| Wiki KLD reference logits (72 GB) | `${MERNIK_DATA_ROOT}/assets/refs/ref_zaya1.5_8b_diffusion_q8_wiki_b512.dat` |

Python envs:

- GPTQ scripts: `${MERNIK_DATA_ROOT}/gptq-venv/bin/python` (Python 3.12, torch
  2.7.1+cu126 — last line with sm_61 wheels — gguf-py, numpy, ml_dtypes).
- MERNIK allocator/eval: `~/.venvs/ar/bin/python`.

Scripts default to binaries in `~/llama.cpp/build/bin/`
(`llama-imatrix`, `llama-perplexity`, `llama-quantize`, `llama-server`)
and `libggml-base.so` in the same directory (`gptq_ggml.py: LIB_PATH`).

## What requires the patch (and what doesn't)

Only **Gram capture** needs the patched `llama-imatrix` — and only once,
when capturing calibration Grams. Everything downstream of existing Gram
dumps runs on stock tooling with no patched binaries involved:

| Stage | Needs patch? |
|---|---|
| Gram capture (`LLAMA_IMATRIX_GRAM_*`) | **Yes** — patched `llama-imatrix` (this repo's patch, §1 below) |
| Compensation + packing (`gptq_q4k_apply.py`, `gptq_apply_dense.py`, sequential driver) | No — pure Python (gptq-venv) over standard GGUF files |
| Serving / scoring the resulting quant | No — stock llama.cpp, any recent build (payloads are native `Q4_K`/`Q6_K`/IQ blocks) |

So a normal llama.cpp checkout is enough to serve and evaluate GPTQ
quants, and to apply compensation to an allocation once Grams exist.
Capturing new Grams is the only step that needs a patched build.
Note the patch instruments `GGML_OP_MUL_MAT`/`MUL_MAT_ID` nodes only:
embedding lookup (`token_embd`, a `get_rows` node) produces no Gram,
so dense embedding tensors keep their baseline payload in the apply
step — their lever is allocation tier, not compensation.

### Newer llama.cpp split-name suffixes (`#sNN`)

Recent llama.cpp builds name captured Grams with split suffixes, e.g.
`blk.14.ffn_gate_up_exps.weight#s30.exp1.gram.f32`. The apply scripts'
manifest parser expects the bare tensor name
(`blk.14.ffn_gate_up_exps.weight.exp1`), so a raw new-style Gram dir
loads `experts=0 skipped=16` and silently writes an uncompensated copy.
Normalize before applying: strip `#s\d+` from each manifest key, create
a flat dir of symlinks with the cleaned file names, and merge the
manifests (one row per Gram). Verified 2026-12-31 on Zaya1.5 (1596
Grams, 1:1 key mapping, no collisions).

## 1. Build llama.cpp with the Gram patch

The patch touches only `tools/imatrix/imatrix.cpp` (+451) and
`tools/imatrix/CMakeLists.txt` (+8: links `CUDA::cublas`/`CUDA::cudart`
and defines `LLAMA_IMATRIX_GRAM_CUBLAS` when `GGML_CUDA=ON`).
It was generated against upstream commit `05acd0303`.

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout 05acd0303          # clean apply; skip on latest if you prefer resolving conflicts
git am /path/to/MERNIK/patches/llama-imatrix-gram-gptq.patch
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build -j8 --target llama-imatrix llama-perplexity llama-quantize llama-server
```

Notes:

- CUDA build is strongly recommended: Gram accumulation on GPU (cuBLAS
  SGEMM) is ~10× faster than the CPU fallback. CPU-only build still works
  (host accumulation + disk flush) but capture is much slower.
- Verify symbols: `nm -D build/bin/libggml-base.so | grep ggml_quantize_chunk`
  (needed by `gptq_ggml.py` for IQ types).
- The patch can be dropped and re-applied any time; MERNIK scripts only
  need the resulting binaries + `libggml-base.so` at the paths above.
  If upstream moved `imatrix.cpp`, resolve conflicts in the Gram sections
  (search for `m_gram_` identifiers).

Gram env vars (read by patched `llama-imatrix`):

| Var | Meaning |
|---|---|
| `LLAMA_IMATRIX_GRAM_DIR` | output dir for `<tensor>.gram.f32` + `manifest.txt`; enables Gram collection |
| `LLAMA_IMATRIX_GRAM_ONLY` | comma substrings matched against tensor names (e.g. `blk.0.,blk.1.`) |
| `LLAMA_IMATRIX_GRAM_FLUSH_MB` | device-Gram flush threshold in MiB (default 128) |
| `LLAMA_IMATRIX_GRAM_APPEND_PARTS=1` | flush writes delta-only part files (no read-modify-write) |
| `LLAMA_IMATRIX_GRAM_HOST_BUFFER=1` | flush device Grams into host RAM maps; disk writes once at end |

## 2. Gram capture

Capture on a Q8_0 GGUF of the model (activations ≈ BF16; BF16 capture
mmaps 17 GB and page-thrashes on small-RAM machines). Recommended:
2-layer groups, parts mode, flush cap above the group's working set
(2 layers ≈ 1.15 GB of Gram buffers → `FLUSH_MB=2048`):

```bash
mkdir -p $W/gram-rlAB2-g00
LLAMA_IMATRIX_GRAM_DIR=$W/gram-rlAB2-g00 \
LLAMA_IMATRIX_GRAM_ONLY="blk.0.,blk.1." \
LLAMA_IMATRIX_GRAM_FLUSH_MB=2048 LLAMA_IMATRIX_GRAM_APPEND_PARTS=1 \
llama-imatrix -m model-Q8_0.gguf -f corpus.raw \
    -o imatrix-out.gguf -c 3072 -np 3 -t 8 -ngl 99 --n-cpu-moe 20
${MERNIK_DATA_ROOT}/gptq-venv/bin/python scripts/merge_gram_parts.py $W/gram-rlAB2-g00
```

Operational rules (all learned the hard way):

- **Working set ≤ flush cap**, otherwise flush-all cycles thrash:
  2 layers ≈ 1.15 GB (cap 2048: single flush at end), 5 layers ≈ 2.9 GB
  (cap 2048: VRAM OOM risk; cap 1024: write thrash; host mode: RAM OOM
  if a browser is open). Default to 2-layer groups.
- **Free RAM matters more than anything**: the Q8 model is mmap-streamed;
  if page cache can't hold it (browser etc. eating RAM), capture drops
  from ~300 tok/s to ~20 tok/s of pure paging. Close Firefox/Discord
  before long captures. Available RAM ≥ 10 GB is the proven regime.
- `-lm none` (malloc load) OOMs a 15 GB machine with a 9 GB model —
  never use. `mlock` is unavailable (memlock limit 8 MB).
- Parts mode (`APPEND_PARTS=1`) is the default; host-buffer mode only
  when RAM is plentiful and browser closed.
- Expert Grams are keyed `<tensor>.exp<N>`; dense Grams by tensor name.
  Shrinkage pooled Hessian for experts = sum of per-expert Grams / total
  tokens (computed by the apply scripts from manifests).

Corpus prep (RL reasoning v0.2 → A/B halves): strip `=== RL/... #id ===`
headers, assign rows by `sha256("rl-heldout-v1|<id>")` parity, take
~128 KB per half (`prepare_rl_split.py` logic; outputs in work dir as
`rlA-128k.raw` / `rlB-128k.raw`, concatenated `rlAB-262k.raw`).

## 3. GPTQ compensation & packing

Defaults from held-out sweeps: `--damp 0.1 --shrink-alpha 256`
(damp sweep is flat 0.03–0.3; experts want shrinkage, dense don't care).

One-shot (Gnom allocation, Q4_K experts only):

```bash
${MERNIK_DATA_ROOT}/gptq-venv/bin/python scripts/gptq_q4k_apply.py \
  --baseline <gnom-quantized.gguf> --source <bf16.gguf> \
  --gram-dir <gram-dir> --out <out.gguf> \
  --damp 0.1 --shrink-alpha 256 --no-base-log
```

One-shot dense allocation (all Q4_K by default; add tiers via `--types`,
e.g. `Q4_K,Q6_K,IQ2_XXS,IQ3_S,IQ2_S,IQ1_M,Q8_0`):

```bash
${MERNIK_DATA_ROOT}/gptq-venv/bin/python scripts/gptq_apply_dense.py \
  --baseline <stock-Q4_K_M.gguf> --source <bf16.gguf> \
  --gram-dir <gram-dir> --out <out.gguf> \
  --damp 0.1 --shrink-alpha 256 --types Q4_K --no-base-log
```

- Output is byte-identical to baseline except rewritten payloads
  (same header/offsets/sizes; asserted at exit).
- Tensors without Grams (token_embd, output) keep baseline payload;
  experts never routed in corpus keep baseline slices.
- IQ/Q8_0/Q5_K tiers go through ggml block-GPTQ (`gptq_ggml.py`,
  adapted from Abyss MIT block-GPTQ): 256-column blocks quantized by
  `ggml_quantize_chunk` with inverse-Hessian importance weights,
  error propagated via Cholesky factor. Q4_K/Q6_K use the finer
  per-column GPTQ loops.

Sequential (chunkwise recapture on hybrid trajectory):

```bash
${MERNIK_DATA_ROOT}/gptq-venv/bin/python scripts/gptq_sequential.py \
  --baseline <stock-Q4_K_M.gguf> --source <bf16.gguf> \
  --corpus <corpus.raw> --out <out.gguf> --work-dir <seq-work> \
  --chunk-size 2 --damp 0.1 --shrink-alpha 256
```

Per chunk: quantize hybrid BF16→Q8_0, capture chunk Grams on hybrid,
GPTQ-compensate chunk (pack to output + write dequantized BF16 back to
hybrid). Resumable: `.capture_done` markers skip finished captures;
compensation re-runs idempotently (weights always from original source).

Held-out check before any full build (train A grams → eval B grams):

```bash
${MERNIK_DATA_ROOT}/gptq-venv/bin/python scripts/gptq_heldout_eval.py \
  --gram-a <dirA> --gram-b <dirB>
```

## 4. Validation gates (project protocol)

Wiki KLD exam (never calibrate on wiki — RL corpus only):

```bash
llama-perplexity -m <candidate.gguf> -f ${MERNIK_DATA_ROOT}/wikitext-2-raw/wiki.test.raw \
  -c 1024 -b 2048 -ub 2048 -s 7 -ngl 99 \
  --kl-divergence --kl-divergence-base \
  ${MERNIK_DATA_ROOT}/assets/refs/ref_zaya1.5_8b_diffusion_q8_wiki_b512.dat
```

Reference `.dat` regeneration (only if missing; 72 GB, needs Q8_0 model
with `--n-cpu-moe 20` to fit VRAM, run without `--kl-divergence` to save
logits instead of comparing):

```bash
llama-perplexity -m <model-Q8_0.gguf> -f wiki.test.raw \
  -c 1024 -b 512 -ub 512 -s 7 -ngl 99 --n-cpu-moe 20 \
  --kl-divergence-base <ref.dat>
```

HumanEval: `scripts/run_humaneval.py` (env-driven, see existing runner
scripts in work dir), then `scripts/duel.py A.jsonl B.jsonl` — a claim
needs all three columns (HE, HE+, empties) to separate.

## 5. Known pitfalls

- gguf-py `TensorInfo.data_offset` is an **absolute** file offset —
  do not add the header size when seeking (corrupts the file shifted
  by ~16 MB; learned the hard way).
- `llama-quantize` with imatrix uses per-element quant weights; our
  custom RTN (ref-fit scales) is ~20% worse than ggml's imatrix RTN —
  always compare GPTQ against the actual baseline payload, not our RTN.
- FP-space compensation + requantization (double rounding) is dead:
  wiki 1.4393 vs RTN 0.5597. Always pack on the final grid.
- F32-stored source tensors (router/gate_inp/norms) are blacklisted from
  compensation: llama-quantize keeps them exact, compensating only adds error.
- Long captures: check `majflt` growth in `/proc/<pid>/stat`; if it
  explodes, RAM is the issue, not the model — free it and restart the group.
