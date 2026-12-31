<div align="center">
  <img src="assets/MERNIK-BANNER.jpg" alt="MERNIK v1.0 banner" width="100%">
</div>

A measure-first, `imatrix`-driven GGUF quantization and model-engineering engine built on top of [llama.cpp](https://github.com/ggml-org/llama.cpp).

Rather than reinventing the core runtime, it builds directly on `llama.cpp`. Any model that `llama.cpp` can load is supported out of the box with no architecture whitelist. Under the hood, tensor metadata + `llama.cpp` importance data are used to allocate per-tensor precision under `--size`, with bottom-up or `--top-down`, learned `Gnom` damage, protected pins, `--pin-small`, layer fusion/merging, smoothing experiments, dry-run preflight verification, and intended-vs-actual `llama-quantize` checks.

## Quick start

```bash
git clone https://github.com/wepiqx/MERNIK.git
cd MERNIK
pip install -r requirements.txt
```

Research scripts that use external model/data files read them from
`MERNIK_DATA_ROOT`. Point it at the storage directory containing paths such as
`assets/models/` and `Downloads/`:

```bash
export MERNIK_DATA_ROOT=/path/to/your/data
```

Some Sensenova experiments also use files under a separate mixed-data
directory; set `MERNIK_MIXED_ROOT` for those. The main quantization CLI does not
need either variable when its input files are provided directly.

Requires Python 3.10+ (developed/tested on 3.12–3.14). Verify a fresh
environment before your first build:

```bash
python main.py --doctor        # after pip install
python scripts/doctor.py --llama.cpp /path/to/llama.cpp   # before install (stdlib-only)
```

`--doctor` checks the interpreter version, the required imports
(`gguf`, `numpy`, `safetensors`, `ml_dtypes`) and `llama-quantize`
discovery (`--llama.cpp` flag / `LLAMA_*` env vars / PATH), printing a
fix hint for every miss. Exit 0 = ready, 1 = required items missing.
`scripts/doctor.py` needs no installed dependencies, so it also works
on a bare clone to tell you exactly what to install/build first.

External llama.cpp tools are required. `llama-quantize` is always needed; `llama-perplexity` + `llama-server` are used for evaluation / verification. Use `llama-quantize` from `PATH`, set `LLAMA_QUANTIZE`, or pass `--llama.cpp`. Related env vars are `LLAMA_PPL` + `LLAMA_SERVER`.

```bash
# Allocation + llama.cpp dry-run; no output model is written.
python main.py --model M.gguf --imatrix M.imatrix.gguf --size 6800

# Build a quantized model.
python main.py \
  --model M.gguf \
  --imatrix M.imatrix.gguf \
  --size 6800 \
  --output M-MERNIK.gguf \
  --run
```

Create `M.imatrix.gguf` with llama.cpp `llama-imatrix`. `M.gguf` should normally be a BF16 or F16 source checkpoint.

### Custom llama.cpp checkout or fork

Point `--llama.cpp` at a checkout root, `build`, `build/bin`, or `llama-quantize` itself. It finds `llama-quantize`, `llama-perplexity`, `llama-server`, sets `LLAMA_QUANTIZE`, `LLAMA_PPL`, `LLAMA_SERVER`, and overrides existing values when binaries are found. A checkout root also works with a non-standard build directory: `build-*` subdirectories (e.g. `build-cuda/bin`) are scanned automatically after the standard `build/bin` locations. For a fork living in a nested directory (e.g. `llama.cpp-dory/build-cuda`), pass that fork's root or build directory directly — it is not discovered from the parent checkout.

```bash
python main.py \
  --llama.cpp /path/to/llama.cpp \
  --model M.gguf --imatrix M.imatrix.gguf \
  --size 6800 --run
```

Use the same flag for **any llama.cpp fork**, including forks adding model architectures, tensor types, patches, or runtime support; build at least `llama-quantize` first. `--llama.cpp` takes precedence over `LLAMA_QUANTIZE` + `LLAMA_PPL` + `LLAMA_SERVER` for discovered binaries, not over model compatibility inside your chosen llama.cpp/fork.

Gnom v5.3.2 policy path is the preferred route for new models (see [Gnom docs](docs/gnom.md)): generate v54 features in one step, then allocate — no per-family prediction tables or pool assembly:

```bash
python3 gnom/build_features.py --model M.gguf --imatrix M.imatrix.gguf \
  --out feats_M_v54.npz --schema v54
python3 main.py \
  --model M.gguf --imatrix M.imatrix.gguf \
  --size 6800 \
  --policy gnom/artifacts/candidates/gnom_policy_v532.safetensors \
  --policy-features feats_M_v54.npz \
  --run
```

The older Gnom v5.3.1 `--netpred` path remains supported for reproducing shipped quants:

```bash
python main.py \
  --model M.gguf --imatrix M.imatrix.gguf \
  --size 6800 \
  --utility gnom \
  --netpred PRED.json \
  --run
```

Choose a `--netpred` table generated for the same model + imatrix; matching family + measured labels improve confidence. `Gnom` can run zero-shot on unseen models. `Gnom` tables are per-model-group predictions, not raw model weights. For new models prefer the `Gnom v5.3.2` policy path (see [docs/gnom.md](docs/gnom.md) for measured build-exam results on dense and MoE models); `Gnom v5.3.1` tables remain supported for reproducing shipped quants.

## Features

- Per-tensor tiers: `IQ1_M`, `IQ2_*`, `IQ3_*`, `IQ4_*`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, plus unavoidable `F32` pins. Below-Q4 tiers unlock automatically when the Q4_K floor does not fit the budget.
- Starts from a Q4_K-class floor, spends remaining bytes on measured or modeled damage, protects small control tensors (`--pin-small`, default **5 MiB** threshold, pinned at **Q8_0** by default; `--pin-small-tier F16` restores F16 pins), and accounts for tied groups, MoE padding, embeddings, output, routers, MTP, F32/F16, and SSM/mHC pins.
- Bottom-up greedy allocation + `--top-down` F16 blending; imatrix scoring; `MSE`; `SMSE`; `SMAPE`; `Gnom`. `SMSE` needs no extra table and beats `MSE`/`SMAPE` on most budgets, especially low / sub-Q4; `Gnom` needs generated `--netpred`, can run zero-shot on unseen models, and `Gnom` > `SMSE` when matching predictions are available.
- [Layer-interleaved fusion + model soup](FUSION.md); [MTP head grafting](MTP.md); [SAGA](SAGA.md); [RINIQ](RINIQ-NEXT.md); [MiMo](MIMO.md); [Ornith](ORNITH.md); [Sensenova](SENSENOVA_LOOP.md).
- [Smoothing v1](smooth_quant.py) + [Smoothing v2 experiments](FUSION.md); **parked, not default; verify KLD before deployment**.
- Real llama.cpp dry-run; intended vs actual tensor types + real size; optional `--verify gpqa|he|all`, verify-only.
- Multiple `--imatrix` consistency checks; llama.cpp receives only the first unless merged upstream.

## GPTQ (llama.cpp-native)

Optional second stage on top of any allocation: Gram matrices are captured
by a patched `llama-imatrix` (GPU accumulation, MoE-expert aware), GPTQ
compensation runs in Python, and codes are packed directly into native
`Q4_K`/`Q6_K` payloads — or any IQ type via ggml's own quantizer
(`ggml_quantize_chunk`). Only Gram capture needs the patched
`llama-imatrix`; compensation/packing and serving run on stock
llama.cpp (see the GPTQ build doc for the stage-by-stage breakdown). No transformers stack: calibration runs on the
same llama.cpp binaries used for serving, including on hardware where
torch GPTQ stacks cannot run. Build, capture rules and measured results:
[GPTQ build & pipeline](docs/gptq-build.md).

## Why not standard llama quants?

Standard `llama.cpp` quants such as `Q4_K_M`, `Q5_K_M`, `Q8_0`, etc. use built-in tensor-type mixtures, not per-tensor damage measured for your checkpoint + calibration. The engine tries to squeeze **maximum intelligence + fidelity to the original BF16 model from the requested `--size`**: spend flexible bytes where they preserve output + capability best, protect cheap-but-critical tensors, retain required pins, and verify actual output. It does not promise every model wins every baseline on every metric; results are model/family + metric dependent.
ps. it does not promise every model wins every baseline on every metric like on low bits below q4
Published checkpoints + per-family cards + measured results live in Hugging Face [`wepiqx`](https://huggingface.co/wepiqx); see [research notes](docs/research-notes.md) only for reproducible lab detail.

## Documentation

#### Tools

- [CLI reference](docs/cli.md) — quantization commands, flags, output, verification
- [Gnom](docs/gnom.md) — learned damage ranker, artifacts, training pipeline
- [GPTQ build & pipeline](docs/gptq-build.md) — Gram capture patch, native packing, capture rules

#### Development

- [Architecture](docs/architecture.md) — tier map, pinning, sizing, llama.cpp discovery, supported model details
- [Evaluation](docs/evaluation.md) — PPL/KLD vs capability verdicts, HumanEval, provenance, reproducibility
- [Research notes](docs/research-notes.md) — measured laws, results, parked experiments
- [Legacy modes](LEGACY.md) — archived flags and reproduction-only utilities
- [Repo hygiene](docs/repo-hygiene.md) — code on GitHub, models/datasets on Hugging Face
- [Contributing](CONTRIBUTING.md) — setup, tests, house rules for contributors

#### Lab notes

- [Diary](DIARY.md)
- [Fusion experiments](FUSION.md)
- [Layer-fusion recipes](RINIQ-NEXT.md)
- [MiMo notes](MIMO.md)
- [MTP notes](MTP.md)
- [Ornith notes](ORNITH.md)
- [SAGA](SAGA.md)
- [Sensenova Loop](SENSENOVA_LOOP.md)
- [Utility metric zoo](README-ZOO.md)
- [Sensenova HF model card](HF_SENSENOVA_README.md)

## Hugging Face

Model quantizations and calibration datasets live under [`wepiqx`](https://huggingface.co/wepiqx), including:

- [MiMo-V2.6-Distill-Qwen-9B-GGUF-MERNIK](https://huggingface.co/wepiqx/MiMo-V2.6-Distill-Qwen-9B-GGUF-MERNIK)
- [NeoHorse-1-9B-MERNIK-GGUF](https://huggingface.co/wepiqx/NeoHorse-1-9B-MERNIK-GGUF)
- [OxCoder-9B-MERNIK-GGUF](https://huggingface.co/wepiqx/OxCoder-9B-MERNIK-GGUF)
- [RINIQ-GGUF](https://huggingface.co/wepiqx/RINIQ-GGUF)
- [RINIQ-NEXT-GGUF](https://huggingface.co/wepiqx/RINIQ-NEXT-GGUF)
- [SenseNova-Loop-9B-MERNIK-GGUF](https://huggingface.co/wepiqx/SenseNova-Loop-9B-MERNIK-GGUF)
- [MERNIK-Fracture](https://huggingface.co/datasets/wepiqx/MERNIK-Fracture)
- [MERNIK-gnom-labels](https://huggingface.co/datasets/wepiqx/MERNIK-gnom-labels)
- [MERNIK-rlmini-kld](https://huggingface.co/datasets/wepiqx/MERNIK-rlmini-kld)

## License

Apache-2.0. Built with [Soulfate24](https://huggingface.co/Soulfate24) KLD work and a long measurement log preserved in [DIARY.md](DIARY.md), [FUSION.md](FUSION.md), [README-ZOO.md](README-ZOO.md), [SAGA.md](SAGA.md), and [LEGACY.md](LEGACY.md).
