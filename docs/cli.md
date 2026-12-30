# CLI reference

Run from the repository root:

```bash
python main.py --model M.gguf --imatrix M.imatrix.gguf --size 6800
```

Without `--run`, MERNIK prints the generated llama.cpp arguments, runs `llama-quantize --dry-run`, audits intended vs actual output, and exits. With `--run`, it writes the quantized GGUF. `--output` defaults to `<model-basename>-MERNIK.gguf` only when `--run` is used and no output path was supplied.

## Basic commands

```bash
# Dry-run allocation
python main.py --model M.gguf --imatrix M.imatrix.gguf --size 6800

# Build output
python main.py --model M.gguf --imatrix M.imatrix.gguf --size 6800 \
  --output M-MERNIK.gguf --run

# Print configuration before dry-run
python main.py --model M.gguf --imatrix M.imatrix.gguf --size 6800 \
  --show-config

# Save final assignments and preflight geometry
python main.py --model M.gguf --imatrix M.imatrix.gguf --size 6800 \
  --dump-alloc allocation.json

# Gnom
python main.py --model M.gguf --imatrix M.imatrix.gguf --size 6800 \
  --utility gnom --netpred PRED.json

# Top-down F16 blending
python main.py --model M.gguf --imatrix M.imatrix.gguf --size 6800 \
  --utility gnom --netpred PRED.json --top-down
```

## Flags

| Flag | Meaning |
|:--|:--|
| `--model M.gguf` | Source GGUF. Required unless verify-only. |
| `--llama.cpp PATH`, `--llama-cpp PATH` | Custom `llama.cpp` checkout / fork root, `build`, `build/bin`, or `llama-quantize` binary. Finds `llama-quantize`, `llama-perplexity`, `llama-server`. Sets / overrides `LLAMA_QUANTIZE`, `LLAMA_PPL`, `LLAMA_SERVER` when found. Works with any llama.cpp fork exposing compatible `llama-quantize`, extra architectures, tensor types, patches. `llama-quantize` itself is required. |
| `--imatrix I.gguf` | Importance lens; repeatable. Required. With multiple files, consistency is checked within `--imatrix-tol`; llama.cpp receives `I[0]`. Queue and binary both use that same first file unless legacy combine is enabled. |
| `--imatrix-tol F` | Max relative spread across repeated imatrix files before refusal; default `0.01`. |
| `--imatrix-method max\|mean` | Legacy combine only; used with `--legacy-modes --imatrix-legacy-combine`. Default `max`. |
| `--size MIB` | Target output size in MiB; default `6800`. The Q4_K floor is tried first. If `--dont-allow-q3` is not set, adaptive lowering uses `IQ2_XXS`, then `IQ1_M`, when needed. Hard F32/F16 pins, output/embedding pins, routers, MTP, and `--pin-small` pins can sit outside the flexible queue but still count against `--size`. |
| `--output O.gguf` | Output GGUF path. Default for `--run`: `<model-basename>-MERNIK.gguf`. |
| `--run` | Execute `llama-quantize`; otherwise allocation + dry-run only. |
| `--utility mse\|smse\|smape\|gnom` | Flexible-budget gain; default `mse`. `gnom` requires `--netpred`. `netpure` and `netfd` are deprecated aliases for `gnom`; `netfd` enables `--top-down`. Archived utilities require `--legacy-modes`. |
| `--netpred P.json` | Gnom predicted-damage table: JSON object mapping `group_tag` → number. Required for `--utility gnom`. |
| `--top-down` | Start flexible tensors at F16, downgrade cheapest-loss-first to fit, then spend slack. Fixed pins and F32 stay outside the queue. |
| `--pin-small [MIB]` | Protect source-compressible 2D tensors whose F16 payload is `< MIB` MiB at `--pin-small-tier` outside flexible budget. Default `5`; bare `--pin-small` means `5`; `--pin-small 0` disables. Existing F32/F16, rank-1, output, token embeddings, routers, MTP are not re-pinned. `--free-pins`, if enabled, disables it. Applies bottom-up and top-down. |
| `--pin-small-tier F16\|Q8_0` | Tier for `--pin-small` tensors; default `Q8_0` since 2026-12-30 (build exam: on the policy path the freed pin bytes improved wiki KLD on MiniCPM5-2B at every budget — 0.0623→0.0561 @1500, 0.0479→0.0455 @1700, 0.0394→0.0339 @1900 — neutral on Spark-1.7B at tight budgets, worse mean but better max at its top budget). `F16` restores the historical pins and remains the switch for ultra-large tiers. Binary-quantizable tensors stay pinned outside the queue either way; tensors the binary keeps at F32 stay at their historical F16 assignment. |
| `--dont-allow-q3` | Keep Q4_K floor when `--size` is too small; fail instead of lowering to IQ2/IQ1. |
| `--verify gpqa\|he\|all` | Verify fresh `--run` output, or verify-only an existing `--output`. Verify-only does not need `--model`/`--imatrix`. Busy GPU ports abort; foreign servers are not killed. |
| `--verify-tag TAG` | Verdict tag; default derived from output basename. |
| `--show-config` | Print tensor map + generated llama.cpp config and exit before dry-run. |
| `--dump-alloc PATH` | Write final tensor map, stats, preflight geometry if available, inputs, command. |
| `--no-preflight` | Skip dry-run intended-vs-actual audit. |
| `--strict-preflight` | Abort if llama.cpp will not write assigned tiers. Default warns loudly and continues. |
| `--legacy-modes` | Unlock archived reproduction modes/flags. See [LEGACY.md](../LEGACY.md). |

Hidden reproduction flags accepted only with `--legacy-modes` include `--legacy-1d`, `--free-pins`, `--max-tier`, `--imatrix-legacy-combine`, `--squeeze`, `--invert`, `--invert-keep`, `--relief`, `--hinge-w`, `--huber-delta`, `--pow-alpha`, `--ssim-table`, `--frag-w`, `--mix-base`, `--mix-top-frac`. `--relief-thr` configures `--relief`; `--allow-q3-or-lower` aliases `--dont-allow-q3`'s inverse but is a hidden reproduction flag. See [LEGACY.md](../LEGACY.md) for exact archived behavior. `--free-pins` lets output/token embeddings/routers/MTP compete for budget instead of fixed pins; `--pin-small` still applies only when `--free-pins` is not set.

### Allocation modes

| `--utility` | When to use |
|:--|:--|
| `mse` | Simplest/default MSE-style baseline; no external damage table. |
| `smse` | Simple robust built-in mixed relative + absolute scoring; no `--netpred`. Better than plain `mse` / `smape` on almost every budget, especially low-budget / sub-Q4; choose `gnom` when matching predictions are available. |
| `smape` | Relative-error barbell allocation; no `--netpred`. |
| **`gnom`** | **Better results when matching predictions are available**; learned per-tensor damage replaces hand-coded gains. Requires generated `--netpred`. Can run **zero-shot** on unseen model/family: generate model-specific `netpred` from current imatrix + features + shipped `Gnom` artifact. Matching family + measured per-model labels improve confidence; no blanket quality guarantee. |

`smse` is self-contained and easy; `gnom` needs a generated `netpred` table. Zero-shot does not require measured per-model labels; matching model/family `netpred`, calibration, measured KLD labels, or matching shipped predictions improve results. `gnom` has stronger measured quality in tested cases, not a blanket guarantee.

```bash
# Simple built-in
python main.py --model M.gguf --imatrix M.imatrix.gguf --size 6800 --utility smse

# Learned, matching family
python main.py --model M.gguf --imatrix M.imatrix.gguf --size 6800 \
  --utility gnom --netpred PRED.json
```

## Executables and environment

| Env | Default purpose |
|:--|:--|
| `LLAMA_QUANTIZE` | `llama-quantize`, used for inspection, dry-run, quantization |
| `LLAMA_PPL` | `llama-perplexity`, used by evaluation/sweep tools |
| `LLAMA_SERVER` | `llama-server`, used by verification/HumanEval tools |
| `VERIFY_GPQA_PORT` | GPQA port; default `28081` |
| `VERIFY_HE_PORT` | HumanEval port; default `28082` |

The exact `LLAMA_QUANTIZE` binary determines which architectures and output tensor types are available; point it at a custom llama.cpp fork if needed. `--llama.cpp PATH` is a shortcut that discovers `LLAMA_QUANTIZE`, `LLAMA_PPL`, `LLAMA_SERVER` from a checkout or `build/bin`, and overrides existing values when binaries are found. Without `--llama.cpp`, `LLAMA_QUANTIZE` can name `llama-quantize` on `PATH`, a checkout binary, or a fork; `LLAMA_QUANTIZE`, `LLAMA_PPL`, `LLAMA_SERVER` remain supported. Model compatibility depends on your chosen `llama.cpp` / fork, not on a MERNIK architecture list.

## Multiple imatrix files

```bash
python main.py --model M.gguf --imatrix A.gguf --imatrix B.gguf ...
```

MERNIK checks `imatrix_divergence`. If mismatch exceeds `--imatrix-tol`, it refuses split-brain allocation. To combine lenses for real:

```bash
llama-imatrix -o merged.gguf --in-file A --in-file B <model> -ngl 99
python main.py --model <model> --imatrix merged.gguf ...
```

Legacy `--legacy-modes --imatrix-legacy-combine` can allocate on combined lenses but still hands llama.cpp only the first file unless code is changed upstream.

## Verification

```bash
python main.py --model M.gguf --imatrix M.gguf.imatrix \
  --size 6800 --output M-MERNIK.gguf --run --verify he
```

```bash
# Verify-only existing output
python main.py --output M-MERNIK.gguf --verify all
```

HumanEval uses `scripts/run_humaneval.py`; HE+ rescoring uses EvalPlus HumanEval+; GPQA uses `scripts/gpqa_duel.py`. Default protocol sampling comes from `protocol.py`: temperature `1.0`, top_p `0.95`, top_k `20`, min_p `0.0`, presence `0.0`, repetition `1.0`, max_tokens `2048`. `HE_*` environment variables can override; see [Evaluation](evaluation.md).

## Useful scripts

```bash
python scripts/audit_tiers.py --model M-MERNIK.gguf
python scripts/audit_tiers.py --model M-MERNIK.gguf --big 10
python scripts/audit_tiers.py --model M-MERNIK.gguf --layer 31
python scripts/audit_tiers.py --model M-MERNIK.gguf --per-layer
```
