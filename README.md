# MERNIK v1.0

**MERNIK** ("the one who measures") is a measure-first, imatrix-driven GGUF quantization protocol. It inspects tensor metadata + llama.cpp importance data, allocates per-tensor precision under `--size`, checks intended vs actual llama.cpp output, and emits or executes `llama-quantize`. Allocation can use imatrix, learned Gnom damage, protected pins, `--pin-small`, bottom-up or `--top-down`; hard F32/F16 pins, embeddings, routers, MTP, SSM/mHC and architecture-specific tensors are preserved according to llama.cpp.

MERNIK does not implement a new inference or quantization engine. It builds on [llama.cpp](https://github.com/ggml-org/llama.cpp); any model that llama.cpp can load can be quantized, with no architecture whitelist in MERNIK.

## Quick start

```bash
git clone https://github.com/wepiqx/MERNIK.git
cd MERNIK
pip install -r requirements.txt
```

Required external tools: `llama-quantize`, `llama-perplexity`, `llama-server`. Point `LLAMA_QUANTIZE`, `LLAMA_PPL`, and `LLAMA_SERVER` at your llama.cpp build, or rely on the configured defaults.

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

Gnom uses measured damage predictions instead of the default MSE heuristic:

```bash
python main.py \
  --model M.gguf --imatrix M.imatrix.gguf \
  --size 6800 \
  --utility gnom \
  --netpred gnom/models/netpred_ling_v5_2026-10-31.json \
  --run
```

Choose a `--netpred` table trained for the same family; shipped `gnom/models/*.json` tables are per-model-group predictions, not raw model weights.

## What MERNIK changes

- Allocates per-tensor tiers: `IQ1_S`, `IQ2_*`, `IQ3_*`, `Q3_K`, `IQ4_*`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, plus unavoidable `F32` pins.
- Starts from a Q4_K-class floor, spends remaining bytes on measured or modeled damage, protects small control tensors (`--pin-small`, default **5 MiB** F16 payload threshold), and accounts for tied groups, MoE padding, embeddings, output, routers, MTP, F32/F16, and SSM/mHC pins.
- Supports bottom-up greedy allocation and `--top-down` F16 blending.
- Uses imatrix importance; multiple `--imatrix` files are checked for consistency but llama.cpp receives only the first unless you merge upstream.
- Runs llama.cpp dry-run preflight to compare intended vs actual tensor types and real size.
- Optional verification: `--verify gpqa|he|all`; verify-only can score an existing `--output`.

## Documentation

#### Tools

- [CLI reference](docs/cli.md) — quantization commands, flags, output, verification
- [Gnom](docs/gnom.md) — learned damage ranker, artifacts, training pipeline

#### Development

- [Architecture](docs/architecture.md) — tier map, pinning, sizing, llama.cpp discovery, supported model details
- [Evaluation](docs/evaluation.md) — PPL/KLD vs capability verdicts, HumanEval, provenance, reproducibility
- [Research notes](docs/research-notes.md) — measured laws, results, parked experiments
- [Legacy modes](LEGACY.md) — archived flags and reproduction-only utilities
- [Repo hygiene](docs/repo-hygiene.md) — code on GitHub, models/datasets on Hugging Face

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

Code canonical repository: [`wepiqx/MERNIK`](https://github.com/wepiqx/MERNIK).

## License

Apache-2.0. Built with [Soulfate24](https://huggingface.co/Soulfate24) KLD work and a long measurement log preserved in [DIARY.md](DIARY.md), [FUSION.md](FUSION.md), [README-ZOO.md](README-ZOO.md), [SAGA.md](SAGA.md), and [LEGACY.md](LEGACY.md).
