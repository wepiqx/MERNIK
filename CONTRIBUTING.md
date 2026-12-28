# Contributing to MERNIK

MERNIK is open-source under Apache-2.0 (see `LICENSE`); contributions are
accepted under the same license. This file is the short version — the
linked docs carry the detail.

## Setup

Short version — full detail in the [README quick start](README.md#quick-start):
`pip install -r requirements.txt`, build llama.cpp tools (`llama-quantize`
required; `llama-perplexity`/`llama-server` for eval), then point MERNIK at
your checkout with `--llama.cpp <path>` (or `LLAMA_QUANTIZE` etc.). Any fork
works — see `docs/gptq-build.md` for the patched build behind the GPTQ
pipeline. Input models are normally BF16/F16 GGUFs plus an imatrix.

Smoke check before opening a PR (dry-run writes no model):

```bash
python main.py --model M.gguf --imatrix M.imatrix.gguf --size 6800
python tests/test_expect.py && python tests/test_provenance.py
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
  label datasets to Hugging Face under **your own** account/org
  (`docs/repo-hygiene.md` describes the split: code here, artifacts on HF).
- llama.cpp changes ship as patches in `patches/` that apply cleanly to a
  stated upstream base — do not vendor a fork into this repo.
- New CLI flags must be documented in `docs/cli.md` in the same change.
  Archived paths belong behind the `--legacy-modes` quarantine, not in the
  default flow.
- Keep changes focused; match the existing style of the file you touch.

## Ways to contribute

- **Code** — allocator, GPTQ pipeline, sweep/eval scripts, tests. New
  llama.cpp forks/architectures are welcome via `--llama.cpp` discovery.
- **Damage labels** — the highest-leverage contribution: run
  `scripts/group_damage_sweep.py` on a model family MERNIK does not cover
  yet (especially new architectures), publish the dataset under your own
  name, and PR the link. Labels are how Gnom generalizes zero-shot;
  follow the protocols in `docs/evaluation.md`.
- **Model builds** — quantize with MERNIK, publish under your own name,
  and share budgets + measured numbers (KLD/PPL/HumanEval).
- **Docs & lab notes** — fixes, clarifications, and measurement-backed
  experiment notes (format: `docs/research-notes.md`) are welcome.
- **Reports with measurements** — intended-vs-actual size/type mismatches,
  dry-run failures: include the command line and llama.cpp version.

CPU-only is fine for allocator work, dry-runs, and labels on small models;
GPTQ Gram capture needs a CUDA llama.cpp build.

## Pull requests & issues

Fork, branch, change, run the tests above, and open a PR that states what
changed and **before/after measurements** (budget size, KLD/PPL/HumanEval
under the protocols above). For issues, include: model architecture,
llama.cpp version/fork, the exact command line, target `--size`, and
whether the problem occurs in dry-run or in the built model.
