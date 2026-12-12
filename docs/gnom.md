# Gnom

**Gnom** is MERNIK's tiny CPU neural ranker. Instead of assigning damage from imatrix magnitude or a hand-written depth law, it predicts which tied groups suffer more measured quantization damage. MERNIK then spends the byte budget accordingly.

Gnom does not replace llama.cpp's quantizer, imatrix, tensor inspection, pinning, tied-group accounting, or size checks. It only supplies per-group predicted damage to the allocator.

## Use

```bash
python main.py \
  --model M.gguf --imatrix M.imatrix.gguf \
  --size 6800 \
  --utility gnom \
  --netpred PRED.json
```

`--netpred` is required. The JSON is an object:

```json
{
  "attn_output@0": 0.00079,
  "ffn_down@0": 0.00078,
  "ffn_gate@1+ffn_up@1": 0.00203
}
```

Keys are `gnom.group_tag` values: tensor type + `@layer`, joined with `+` for tied groups; global tensors use `global`. Values are numeric predicted damage. `gnom.coverage` reports `hit/total`; missing groups default to `0`, are considered first for demotion / never upgraded in bottom-up, and should not be treated as a correct prediction. Use a table generated for the same model + imatrix; matching model/family + measured labels improve confidence.

### Zero-shot

**`Gnom` supports zero-shot on unseen model/family.** Generate model-specific `netpred` from current imatrix + features + a matching-schema shipped `Gnom` k-fold artifact; per-model measured KLD labels aren't mandatory. No incompatible `netpred` from another architecture unless using explicit strict-LOMO/zero-shot artifacts trained for it. `Gnom` does not mean automatic family inference; choose a sensible `family` / artifact when a k-fold artifact requires one.

**`Gnom v5.3.1` currently has the best zero-shot.** It uses schema `v53`, `36→48→24→8→1`, k-fold `Gnom` artifacts such as `gnom_kfold_v531_36x48x24x8x1`, 5 folds × 3 seeds. Zero-shot quality is stronger on **dense** models; **MoE** is weaker on average; in some zero-shot MoE runs `Gnom` can still outperform `SMSE`; matching family + measured calibration improves results.

Aliases:

- `--utility netpure` → `gnom` bottom-up, deprecated.
- `--utility netfd` → `gnom` top-down, enables `--top-down`, deprecated.

## What is trained

Targets are **measured KLD-family damage**, not PPL-only damage. Current teacher fields include:

- `damage_kld` — mean KLD
- `damage_kld_max` — tail / max KLD
- `damage_kld_median` — median KLD
- `damage_dp_rms` — output-distribution shift / RMS Δp
- `damage_same_top` — argmax preservation

Censored labels (`damage=null`, terminal records) are excluded, never imputed. Corpus shipped for reproduction:

```text
corpus/rl_reasoning_mini.raw   343 prompts, 479,633 B
sha256 prefix: 82b2e153…de400866fbe
```

Main measured-label source: [`MERNIK-Fracture`](https://huggingface.co/datasets/wepiqx/MERNIK-Fracture), a KLD-only, five-column, per-tensor/group reasoning-corpus dataset. Early labels: [`MERNIK-gnom-labels`](https://huggingface.co/datasets/wepiqx/MERNIK-gnom-labels), [`MERNIK-rlmini-kld`](https://huggingface.co/datasets/wepiqx/MERNIK-rlmini-kld).

## Feature pipeline

Gnom training uses `gnom/build_features.py`, which reads GGUF source weights + imatrix + model metadata into per-tensor features, then `train_gnom` / `train_multi`, `scripts/consolidate_labels.py`, and prediction generation. Feature schemas are artifact-specific: historical Gnom-0.1/v5.1/v5.2/v5.3 artifacts are not automatically interchangeable. Runtime `--netpred` does not require those feature files; it needs only final per-group numeric predictions.

`scripts/pack_gnom.py` packages separate Gnom safetensors experiments. `load_gnom.py` can inspect supported self-describing safetensors k-fold artifacts, separate from `main.py --netpred`; it exposes `load`, `families`, `predict`. `safetensors` is required for that helper / packer, although not used by MERNIK's `mse` path.

## Shipped artifacts

Production examples under `gnom/models/` when matching `Gnom` artifacts are installed:

- `netpred_ling_v5_2026-10-31.json` — Ling v5 per-group predictions
- `netpred_ornith_v5_2026-10-31.json`
- `netpred_spark17_v5_2026-11-11.json`
- `netpred_mellum_v531_mtp.json`
- `netpred_sensenova_v531_5l_std_lingmoe.json`
- `netpred_lingloop_v531_lingmoe.json`
- `netpred_minicpm5_v531_lingmoe.json`
- `netpred_unloop_v531_rl9b.json`

Self-describing `gnom/artifacts/` examples:

```text
gnom_ensemble_v4_2026-10-31.safetensors
gnom_kfold_v5_2026-10-31.safetensors
```

Current v5 k-fold artifact metadata schema is **`MERNIK.gnom.multinet.v5`**; shipped description: 5-fold within-family × 3 seeds, folds grouped by unit tag, **75 nets / 166,675 params**, clean pool `n=1165`, quantizer pins filtered. Held-out/out-of-fold Spearman mean **0.527**; per-family values include `rl17 +0.738`, `lfm3 +0.659`, `rl4b +0.615`, `rl9b +0.489`, `ling_moe +0.134`. `gnom_ensemble_v4_2026-10-31.safetensors` is transfer-floor / strict-LOMO, not automatically the best in-family table. Honest limits: dense decoders work; Ornith moderate; MoE weak; missing expert-routing signal; no guaranteed cross-family transfer.

## Evaluation / findings

Gnom is evaluated by **allocation quality per byte**, not just PPL. Relevant measured checks include KLD mean / median / max / 99.x tails, RMS Δp, same-top, PPL canary, HumanEval / HumanEval+, empty counts, duels vs stock Q4_K_M / Q8_0 / SMSE / hand-law, LOMO / strict leave-one-model-out. PPL and KLD don't certify capability; verdict columns need sample-size caveats. See [Evaluation](evaluation.md) and [Research notes](research-notes.md).

Notable measured result: Ling-3.0-tiny `WFGNOMV5` water-fill + v5 vs NETPURE / stock Q4 at matched size improved mean KLD, median KLD, PPL in several rungs; tail max sometimes traded. Ling NETPURE-4500 once beat stock Q4_K_M on KLD at lower size; stock Q6_K was separate higher-budget. Ornith blind Gnom vs SMSE tied capability while improving/worsening individual fidelity columns inside noise; don't flatten every result into "Gnom always wins". Negative / parked experiments remain in research notes.
