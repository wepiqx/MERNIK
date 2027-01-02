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

Keys are `gnom.group_tag` values: tensor type + `@layer`, joined with `+` for tied groups; non-blk tensors keep their names (`token_embd`, `output`). Values are numeric predicted damage. `gnom.coverage` reports `hit/total`; missing groups default to `0`, are considered first for demotion / never upgraded in bottom-up, and should not be treated as a correct prediction. Use a table generated for the same model + imatrix; matching model/family + measured labels improve confidence.

### Zero-shot

**`Gnom` supports zero-shot on unseen model/family.** Generate model-specific `netpred` from current imatrix + features + a matching-schema shipped `Gnom` k-fold artifact; per-model measured KLD labels aren't mandatory. No incompatible `netpred` from another architecture unless using explicit strict-LOMO/zero-shot artifacts trained for it. `Gnom` does not mean automatic family inference; choose a sensible `family` / artifact when a k-fold artifact requires one.

**`Gnom v5.3.1` tables remain supported; for new zero-shot work prefer the v5.3.2 policy path below** (simpler workflow, comparable measured quality — see the build exam there). v5.3.1 uses schema `v53`, `36→48→24→8→1`, k-fold `Gnom` artifacts such as `gnom_kfold_v531_36x48x24x8x1`, 5 folds × 3 seeds. Zero-shot quality is stronger on **dense** models; **MoE** is weaker on average; in some zero-shot MoE runs `Gnom` can still outperform `SMSE`; matching family + measured calibration improves results.

#### Zero-shot workflow (worked example: MiniCPM5-15B-A2.5B-Unbound)

For a model with no measured labels of its own: convert → imatrix →
features → netpred → allocate. All commands below were run as-is
(work dir holds generated files; replace paths for your model).

```bash
# 1. HF safetensors -> BF16 GGUF (llama.cpp convert script; arch must be
#    supported by your llama.cpp build — check conversion/<arch>.py)
python3 convert_hf_to_gguf.py <hf-dir> \
  --outfile MiniCPM5-15B-A2.5B-Unbound-BF16.gguf --outtype bf16

# 2. Quantized twin for imatrix generation (Q4_K_M ~10 GB for 15B;
#    -ngl 99 with --n-cpu-moe N sized to fit VRAM, raise N on OOM)
llama-quantize <model-BF16.gguf> <model-Q4_K_M.gguf> Q4_K_M
llama-imatrix -m <model-Q4_K_M.gguf> -f corpus/rl_reasoning_v0.2.raw \
  -o <model-imatrix.gguf> -c 1024 -t 8 -ngl 99 --n-cpu-moe 5

# 3. Per-tensor features (schema must match the artifact below)
python3 gnom/build_features.py --model <model-BF16.gguf> \
  --imatrix <model-imatrix.gguf> --out features_<model>_v53.npz --schema v53

# 4. Netpred table from a shipped k-fold artifact
python3 scripts/predict_netpred.py \
  --artifact gnom/artifacts/candidates/gnom_kfold_v531_5l_std_lingmoe_2026-11-18.npz \
  --family ling_moe \
  --features features_<model>_v53.npz \
  --model <model-BF16.gguf> --imatrix <model-imatrix.gguf> \
  --base-bpw 5.5 --drop-bpw 4.5 --out netpred_<model>_v531_lingmoe.json

# 5. Allocate (dry-run first: drop --run to preview, --dump-alloc to save)
python3 main.py --model <model-BF16.gguf> --imatrix <model-imatrix.gguf> \
  --size 8500 --utility gnom --netpred netpred_<model>_v531_lingmoe.json \
  --pin-small 5 --output <model-MERNIK-Gnom-v531-8500.gguf \
  --dump-alloc <model-gnom-8500-alloc.json
```

Sanity checks before trusting a generated table: key count should match
the shipped table for the same architecture (166 units for
MiniCPM5-15B), and a Spearman comparison against any existing table for
a sibling checkpoint should be high (Unbound regenerated with the v531
lingmoe artifact vs base MiniCPM5 table: 0.89). Artifact choice matters:
the small v53 candidate trunk (36→8→4→1) produces a differently-scaled
table whose allocator saturates at 8365 MiB on MiniCPM5-15B and never
upgrades — use the artifact generation that produced the shipped tables
for the family (here the v531 lingmoe npz above), and compare dry-run
tier distributions before building.

Waterfill alternative allocation (same netpred+imatrix, continuous
objective): `scripts/waterfill.py --sizes 8500,9000,9500 --alpha 2.0`
prints predicted damage vs the Gnom baseline alloc per size. Note its
Q4 floor: targets below the all-Q4_K size are infeasible there
(Gnom greedy can still go lower via IQ tiers).

Aliases:

- `--utility netpure` → `gnom` bottom-up, deprecated.
- `--utility netfd` → `gnom` top-down, enables `--top-down`, deprecated.

## v5.3.2 policy path

v5.3.2 replaces damage-table → greedy allocation with a learned
allocation map. A hybrid policy net (`scripts/train_policy_gnom.py`)
takes pooled unit features (`--schema v54`: v53 + `is_token_embd` /
`is_output` indicators — in v53 embedding and head tensors are
indistinguishable although measured damages differ up to 30×) plus
budget features, and outputs per-unit tier logits supervised by
teacher allocations computed from **measured** damages
(`scripts/policy_teacher_maps.py`), with an auxiliary damage_kld
regression head. `main.py --policy ARTIFACT --policy-features FEATS`
projects the map through the usual pin law + exact-size repair;
`output`/`token_embd` are policy-decided on this path (measured
embd damage Q5_K→Q4_K: Spark17 tied +0.0187, Spark4B tied +0.0138,
MiniCPM5-2B token_embd +0.0003 / output +0.0102 — the latter the
single most damaging unit to demote on that model).

```bash
python3 gnom/build_features.py --model M.gguf --imatrix M.imatrix.gguf \
  --out features_M_v54.npz --schema v54
python3 main.py --model M.gguf --imatrix M.imatrix.gguf --size 6800 \
  --policy gnom/artifacts/candidates/gnom_policy_v532.safetensors \
  --policy-features features_M_v54.npz --run
```

Exams gate this path (see `docs/evaluation.md`): **LOMO v1**
(`scripts/lomo_v1.py` — strict leave-one-model-out regret vs the
measured oracle + canonical Spearman + embd slice) and **SOOM**
(`scripts/soom.py` — cross-model drift when a family joins training).
Measurements: holdout damage Spearman 0.37 (rl17) / 0.30 (2B)
vs timp −0.13 / 0.27; core regret@mid 1.07–1.17 / 1.11–1.44; SOOM
shows no harmful interference between tested families (≤13% MiB
churn, flat regret on others).

**Build exam** (`scripts/policy_exam.py`, 2026-12-30; wiki KLD vs BF16
reference, mean — lower is better; `v532+q8p` = policy with
`--pin-small-tier Q8_0`, the default since this exam):

| Cell | v5.3.1 | v5.3.1 free-pins | v5.3.2 | v5.3.2+q8p |
|---|---:|---:|---:|---:|
| Spark-1.7B @1000 | 0.310 | 0.286 | **0.278** | 0.279 |
| Spark-1.7B @1080 | 0.250 | 0.238 | 0.211 | **0.208** |
| Spark-1.7B @1160 | 0.189 | **0.163** | 0.207 | 0.219 |
| MiniCPM5-2B @1500 | 0.061 | 0.068 | 0.062 | **0.056** |
| MiniCPM5-2B @1700 | 0.048 | 0.068 | 0.048 | **0.046** |
| MiniCPM5-2B @1900 | 0.048 | 0.068 | 0.039 | **0.034** |

Stock `Q4_K_M` measured for scale: Spark-1.7B 0.346 @1056 MiB,
MiniCPM5-2B 0.062 @1489 MiB (mean tied with v5.3.2 there, but max KLD
6.78 vs 3.31). Worst-token behaviour is where the policy path gains
most on MiniCPM5-2B: max KLD 3.3–3.6 across budgets vs 5.1–8.2 for
v5.3.1, because the older allocator saturates there (caps at
1592 MiB, free-pins at 1470 MiB) while the policy spends the full
target within ~5 MiB. Known weakness, stated plainly: near the top
of the budget range (Spark-1.7B @1160) the policy under-upgrades
(`token_embd` stays Q4_K where the measured oracle takes Q5_K) and
loses on mean KLD.

**MoE check** (Zaya1.5-8B-Diffusion, unseen family; wiki KLD vs the
Q8_0 reference, 2026-12-30; allocation only, no GPTQ compensation):
v5.3.2 @5200 mean **0.4376** / same-top 65.2% vs v5.3.1 0.5597 /
62.3% and stock Q4_K_M 1.2006 / 45.9%; @6140 mean **0.3258** /
70.9% vs v5.3.1 0.4334 / 66.7% and stock Q5_K_M 0.4737 / 63.1%
(bigger file). Tail caveat at 5200: one chunk blew up (max 336.9 vs
156.4) while the 99.9%/99% tails improved (26.9/8.7 vs 36.8/11.6).
External GPTQ reference (Xylolabs Q4_K_M), measured by us against
the same Q8_0 reference at `-b2048` (their own BF16-ref benchmark
reports 0.2996): mean 0.3248 @5353 MiB — the remaining gap at
comparable size is what GPTQ error compensation buys; our own
GPTQ stage can be layered on the same allocation.

**Adoption:** v5.3.2 is now the preferred path for new work even
where v5.3.1 tables remain competitive, because the workflow is
simply better for new users and contributors: one
`build_features --schema v54` command per model (no pool assembly,
no per-family netpred tables to pick, embd/output decided by the
policy, exact-size projection in `project()`), and `--doctor` /
dry-run checks are the same as for every other path. v5.3.1
`--netpred` remains fully supported for reproducing shipped quants.

### Adding a family to the policy (teacher maps)

Teacher allocation maps (`scripts/policy_teacher_maps.py`, `FAMILIES`)
need three things per family:

1. **Model geometry** — a GGUF of the architecture. Only tensor names,
   shapes, tied groups and the pin law are read, so a quantized GGUF is
   enough for the teacher step; a BF16 GGUF is needed separately to build
   the v54 feature file (`gnom/build_features.py` reads weight statistics).
   A fine-tune of the same architecture (e.g. Ornith heretic vs Qwen3.5
   base) shares geometry — labels measured on one can use the other's
   GGUF.
2. **Imatrix** — the same one used for the target quant.
3. **Measured damage labels** in `$MERNIK_DATA_ROOT/assets/labels`
   (rows with `unit` + `damage_kld`; `BASELINE` is skipped).

Then: build `--schema v54` features, add the family to `FAMILIES`
(model/imatrix/label filenames), run the teacher script, point the
family's pool spec (`gnom/pool_fracture_v532.json`) at the real v54 npz
instead of a zero-padded placeholder, and retrain
(`scripts/train_policy_gnom.py --teacher <all teacher_maps*.jsonl>`).
rl9b (Qwen3.5-9B / Ornith family) was added this way on 2026-12-31
(138 groups, 103 measured units, val tier acc 0.944 / damage Spearman
0.820). Mellum labels exist (`mellum_mtp_q4_kld*.jsonl`) but its model
weights are off-disk, so its teacher map waits for a GGUF.

Projection note: `policy_predict.project()` enforces a Q4_K floor when
the target fits the all-Q4 map plus mandatory pins — repair undoes
upgrades first and never barbellizes cheap units into IQ tiers at
comfortable budgets. Sub-Q4 rungs are only used below the Q4 floor.
The MTP/nextn block deploys at Q5_K since 2027-01-01 (F16 until
2026-12-31, then Q8_0 for a day: the F16 MTP block cost ~464 MiB on
Qwen3.5-9B and squeezed main layers into IQ1 at 5500 MiB; the Q5_K A/B
showed unchanged main-model KLD and no draft-acceptance loss on a
single probe prompt).

**v533 metric heads + v533.1 repair risk:** `gnom_policy_v533_metrics`
adds auxiliary heads for `damage_kld_max/median`, `damage_dp_rms` and
`damage_same_top`. `--policy-risk multi` (**default since 2027-01-01**)
ranks repair steps by a standardized composite of all heads instead of
mean `damage_kld` alone; `--policy-risk mean` restores the old signal.
Paired build/KLD A/B on Qwen3.5-9B and Spark17 showed multi improves
mean/median/p99/same-top at every tested budget, with the largest gains
under pressure (see `docs/research-notes.md` 2027-01-01 table). The
composite weights are first-test values pending calibration.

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
