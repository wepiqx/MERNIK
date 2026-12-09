# Repository hygiene

Canonical source:

- **Code / documentation / calibration corpus / tests:** [`wepiqx/MERNIK`](https://github.com/wepiqx/MERNIK) GitHub `main`.
- **Models / quantized checkpoints / calibration artifacts / generated datasets:** Hugging Face [`wepiqx`](https://huggingface.co/wepiqx); not duplicate source-code mirrors on HF.
- **Licensing:** Apache-2.0.

Push local `main` to GitHub `origin`. No generated model weights, temporary logs, release PIDs, `__pycache__`, local `agent_handoff`, or secrets in commits. HF uploads use `hf upload`, not ad hoc raw REST writes. Before committing inspect `git status`, `git diff`, `git log --oneline -10`; stage only intended files. No token in `git remote -v`, logs, commits, notes. Sanitize remote URLs; revoke embedded secrets.

`MERNIK-gnom` references repointed where present. `MERNIK` provides Gnom integration `gnom.py`, `load_gnom.py`, `scripts/pack_gnom.py`, and matching-schema `Gnom` artifacts + prediction JSONs can come from a matching `Gnom` checkout. `gnom/`, `tinynet.py`, `train_net.py`, artifacts, and prediction JSONs are `.gitignore`d / separate local or external `Gnom` content unless committed explicitly. References to old HF `wepiqx/MERNIK-gnom`, old HF `wepiqx/MERNIK` source mirror, or `wepiqx/MERNIK` HF code links are not current; canonical code links are `https://github.com/wepiqx/MERNIK`.

Separate active repositories not removed by code/model separation cleanup:

- `wepiqx/MERNIK-Fracture`
- `wepiqx/MERNIK-gnom-labels`
- `wepiqx/MERNIK-rlmini-kld`
- model quantization repositories under `wepiqx`
- `wepiqx/ashq1-damage-labels`, `wepiqx/minicpm5-2b-damage-labels`, etc. unless separately requested

Do not delete `MERNIK-gnom-labels`, `MERNIK-rlmini-kld`, `MERNIK-Fracture`, `MERNIK-*`, `ASHQ1`, `RINIQ`, `SenseNova`, or model repos merely because root README is shorter. Re-point references from deleted mirrors to canonical source; check GitHub + HF + profile + READMEs before removing anything. No deletion without explicit permission.
