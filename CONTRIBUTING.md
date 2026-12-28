# Contributing to MERNIK

MERNIK is open-source under Apache-2.0 (see `LICENSE`); contributions are
accepted under the same license. This file is the short version — the
linked docs carry the detail.

## Setup

Python dependencies (a recent CPython 3.10+ in a venv is fine):

```bash
pip install -r requirements.txt
```

You also need llama.cpp tools: `llama-quantize` is always required,
`llama-perplexity` and `llama-server` are used for evaluation/verification.
Build your own checkout (or use any fork — see `docs/gptq-build.md` for the
patched build used by the GPTQ pipeline) and point MERNIK at it:

```bash
python main.py --llama.cpp /path/to/llama.cpp \
  --model M.gguf --imatrix M.imatrix.gguf --size 6800
```

`--llama.cpp` accepts a checkout root, its `build`/`build/bin`, or the
`llama-quantize` binary itself; `LLAMA_QUANTIZE` / `LLAMA_PPL` /
`LLAMA_SERVER` env vars work too. Input models are normally BF16/F16 GGUFs
plus an imatrix from `llama-imatrix`. Calibration corpora and damage labels
live on Hugging Face (`wepiqx/MERNIK-rlmini-kld`,
`wepiqx/MERNIK-Fracture`) — see `docs/repo-hygiene.md`.

Smoke check (dry-run: allocation + llama.cpp preflight, no model written):

```bash
python main.py --model M.gguf --imatrix M.imatrix.gguf --size 6800
python tests/test_expect.py
python tests/test_provenance.py
```

## Code map

- `main.py` — CLI entry point: allocation, build, verification modes.
- `classifier.py`, `constants.py` — tier ladder, pins, sizing, the allocator.
- `quantizer.py`, `preflight.py`, `verify.py` — llama.cpp invocation,
  dry-run checks (intended vs actual types/sizes), `--verify` runners.
- `gnom/`, `load_gnom.py`, `train_net.py` — Gnom feature building, training,
  prediction (`scripts/predict_netpred.py` is the canonical predictor path).
- `scripts/` — damage sweeps, GPTQ pipeline, eval harnesses (HumanEval duel,
  KLD exam). GPTQ usage: `docs/gptq-build.md`.
- `docs/` — user/developer guides; `DIARY.md`, `FUSION.md`, `SAGA.md` etc.
  are lab notes. `LEGACY.md` describes quarantined legacy modes.

## House rules

MERNIK is **measure-first**: claims need numbers under the repo protocols
(`docs/evaluation.md`).

- Wiki corpora are **evaluation only** — never calibrate on your test set.
  Calibration uses RL-reasoning corpora; KLD reports mean/median/max/RMSΔp/
  same-top against a Q8_0 reference, capability claims use HumanEval
  HE/HE+ on all columns.
- No binaries in git: `*.gguf`/`*.dat` are ignored. Publish models and
  label datasets to Hugging Face under `wepiqx` (`docs/repo-hygiene.md`).
- llama.cpp changes ship as patches in `patches/` that apply cleanly to a
  stated upstream base — do not vendor a fork into this repo.
- New CLI flags must be documented in `docs/cli.md` in the same change.
  Archived paths belong behind the `--legacy-modes` quarantine, not in the
  default flow.
- Keep changes focused; match the existing style of the file you touch.

## Pull requests & issues

Fork, branch, change, run the tests above, and open a PR that states what
changed and **before/after measurements** (budget size, KLD/PPL/HumanEval
under the protocols above). For issues, include: model architecture,
llama.cpp version/fork, the exact command line, target `--size`, and
whether the problem occurs in dry-run or in the built model.
