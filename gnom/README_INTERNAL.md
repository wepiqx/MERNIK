# Gnom — внутренняя история и заметки

**INTERNAL. Не для публикации.** Это наша рабочая тетрадь: что пробовали,
что получилось, что сломалось и куда копать. Публиковать только через
`gnom/README.md` и только после отдельного решения.

Дата последней записи: 2026-11-13.

## Коротко

- Deploy не меняем: `gnom/artifacts/gnom_kfold_v5_2026-10-31.safetensors`
  (grouped within-family mean **+0.527**; strict-LOMO floor v4 **+0.309**).
- v5.1 — semantic/MoE-колонки: локальный Ling-плюс, общего выигрыша нет.
  Не пакуем.
- v5.2 — within-tensor expert dispersion: negative, router-колонки мёртвые.
  Не пакуем.
- v5.3 — layer/tensor-relative: на 8-файловом pool full-vs-masked даёт
  kfold trunk **0.611 vs 0.598**, modelbias **0.597 vs 0.590**, но LOMO
  trunk **0.380 vs 0.398**, modelbias **0.405 vs 0.377**. Разницы меньше
  MDE; устойчивого выигрыша нет. Не пакуем.
- v5.4 — экспериментальные `imatrix_expert_*` (35 колонок, **не** v5.3+1):
  kfold trunk **0.591 vs 0.584**, modelbias **0.501 vs 0.531**; strict LOMO
  **0.398/0.305 vs 0.395/0.391**. Builder в репо отсутствует; считаем
  архивным экспериментом, не используем без восстановления кода.
- **Активный источник labels — Mellum KLD v2**:
  `corpus/rl-reasoning-kld.raw` (277 prompts, 188 chunks,
  SHA `633b7d52…b7b6529b`), Q8 ref PPL **11.2900**, BASELINE KLD
  **0.040195**. Sweep `mellum_mtp_q4_kld_rlkld.jsonl` идёт.
- **Решение:** после sweep добавить Mellum **девятым файлом** в новый
  v5.3-pool; strict LOMO проверять на Mellum. Старый 8-файловый pool не
  мутировать. v5.4 — только после восстановления builder.

## Восстановление кода (2026-11-12)

- `build_features.py` и `tinynet.py` восстановлены из pyc + старых версий HF.
  Проверка байт-в-байт: `spark17`, `ling` (MoE) и `mellum_mtp` для схем
  v51/v52/v53 — `X`, `names`, `feature_names`, `feature_version` совпадают.
- `moe_ffn_ratio`: архивные v5.1–v5.3 используют
  `log2((expert_ffn+1)/(hidden+1))/4`; в выжившем pyc был вариант
  `log2(expert_ffn+1)/(hidden+1)/4`. По умолчанию стоит архивный
  (`moe_ffn_mode="archive"`), pyc-вариант доступен явно.
- `kfold_eval.py` восстановлен с group-balanced folds и `--target-z`;
  `strict_lomo.py` уже был свежим. `predict_net.py`/`ssim_damage.py`
  переведены с удалённого `model_reader` на `llama_inspect`.
- `train_gnom.py` и `train_multi.py` проходят smoke-тренировку на v5.3 pool;
  `predict_net.py` пишет 112 ключей для Spark-1.7B.
- README-числа воспроизводятся как среднее seeds 7/8/9: kfold v5.3
  **0.611/0.597/0.376**, strict LOMO **0.380/0.405**. Отдельный seed 7
  сравнивать с ними нельзя — это был не тот экзамен.
- Код залит в HF `wepiqx/MERNIK-gnom` (`a776db1`); локальный бэкап:
  `/mnt/Vsio/assets/backup/gnom_code_2026-11-12.tar.gz`.

## Экзамены

Две разные величины, не смешивать:

- **Within-family grouped kfold** — 5 folds по unit tag, seeds 7/8/9.
  Это deploy-экзамен: train и test из одной семьи.
- **Strict LOMO** — модель целиком выкинута из train; это перенос на
  невиданную архитектуру. Для Mellum это главный экзамен.

MDE: single-fold kfold ≈ **0.185**, strict LOMO ≈ **0.086**. Любая
разница меньше этого — шум, а не «стало лучше».

## v5 (baseline, 2026-10-31)

| family | 5-fold within-family (deploy) | LOMO floor (new family) |
|:---|---:|---:|
| rl17 (1.7B) | +0.738 | +0.714 |
| rl4b (4B) | +0.615 | +0.708 |
| lfm3 (3rd arch) | +0.659 | +0.522 |
| rl9b (Ornith-9B) | +0.489 | −0.169 |
| ling_moe (MoE) | **+0.134** | **−0.228** |
| mean | **+0.527** | **+0.309** |

- Ling — не «ноль»: within-family у него был реальный плюс **+0.134**.
  Ноль/минус был на LOMO, то есть при переносе на новую MoE-семью.
- Публичные числа v5 нельзя смешивать с v4 LOMO floor: это разные
  экзамены.

## v5.1 (2026-11-04)

Схема: **18 старых колонок + 12 новых = 30 raw columns**; в pool
добавляются `base_bpw`/`drop_bpw` → `X` = 32 колонки.

Новые колонки: `is_attn`, `is_ffn`, `is_expert`, `is_router`,
`is_shared_expert`, `is_norm`, `is_ssm`, `is_mtp`, `moe_log2_experts`,
`moe_active_ratio`, `moe_ffn_ratio`, `is_other`.

Таксономия prefix-based: `ffn_down_exps` → `ffn_down` + `is_expert`,
`attn_q/k/v` → `attn_qkv`, `*_shexp` → `is_shared_expert`. Raw names и
hash-фичи в сеть не попадают.

Strict LOMO, seed 7, old → v5.1:

| variant | old | v5.1 |
|:---|---:|---:|
| trunk | 0.354 | 0.382 |
| modelbias | 0.275 | 0.459 |
| moeshared | crash | 0.100 |

Ling отдельно: within-family trunk **+0.134 → +0.203**, moeshared
**+0.303**; LOMO trunk **−0.164 → −0.055**, modelbias **−0.137 → −0.015**.

Вывод: новые колонки дают modelbias-выигрыш, но не общий trunk-выигрыш.
Внутри Ling почти весь плюс идёт от старой таксономии/timp, а не от
model-level MoE-скаляров.

## v5.2 — within-model expert dispersion (2026-11-05)

Цель: дать сети признаки, которые меняются внутри модели, а не
model-level константы. Схема `gnom-v5.2`: 30 колонок v5.1 + 8:

```
30 moe_expert_norm_cv
31 moe_expert_norm_entropy
32 moe_expert_top1_share
33 moe_expert_gini
34 moe_expert_max_mean
35 moe_router_norm_cv
36 moe_router_norm_entropy
37 moe_router_top1_share
```

**Важно:** router-колонки 35–37 мертвы. Ни в одном labels-файле нет
`gate_inp`/router-тензоров, поэтому в training pool они нули. Реально
v5.2 — это 5 живых expert-колонок.

A/B grouped 5-fold, seeds 7/8/9, full v5.2 против masked v5.2:

| exam | masked | full |
|:---|---:|---:|
| pooled trunk | 0.622 | 0.605 |
| pooled modelbias | 0.550 | 0.529 |
| Ling trunk | 0.241 | 0.205 |
| Ling modelbias | 0.295 | 0.247 |

Strict LOMO: mean trunk **0.431 → 0.461**, modelbias **0.400 → 0.392**;
Ling trunk +0.096, Ling modelbias −0.065. Всё на границе/ниже MDE.

Вывод: v5.2 **не пакуем**. Within-model dispersion по нормам экспертов —
не тот сигнал; он слабо связан с damage и добавляет коллинеарность.

## v5.3 — layer/tensor-relative (2026-11-05)

Схема `gnom-v5.3`: 30 колонок v5.1 + 4:

```
30 timp_vs_layer_median
31 tensor_rank_in_layer
32 tensor_share_of_layer
33 type_relative_timp
```

Это первые **34 raw columns**; pool добавляет `base_bpw`/`drop_bpw` →
`X.shape=(1165, 36)` на 8-файловом pool. Builder есть:
`build_features.py --schema v53`.

A/B на `pool_fracture_lfm3_2026-11-04_v53.json`, seeds 7/8/9, full v5.3
против masked-v5.3 (4 новые колонки обнулены):

| exam | masked | full |
|:---|---:|---:|
| grouped kfold trunk | 0.598 | 0.611 |
| grouped kfold modelbias | 0.590 | 0.597 |
| grouped kfold moeshared | 0.376 | 0.376 |
| strict LOMO trunk | 0.398 | 0.380 |
| strict LOMO modelbias | 0.377 | 0.405 |
| strict LOMO moeshared | 0.168 | 0.168 |

Разницы меньше MDE (0.185 kfold, 0.086 LOMO). Направление смешанное:
trunk kfold чуть выше, trunk LOMO чуть ниже; modelbias наоборот. Это не
устойчивый выигрыш, поэтому **deploy остаётся v5**.

Тем не менее v5.3 упакован как экспериментальный кандидат:
`gnom/artifacts/candidates/gnom_kfold_v53_2026-11-12.safetensors`
(36 cols, 5 folds × 3 seeds, dims `36,8,4,1`). Family-mean OOF **+0.542**
против **+0.527** у v5; по семьям lfm3 +0.706, ling_moe +0.129,
rl17 +0.787, rl4b +0.630, rl9b +0.460. Артефакт опубликован в HF
`wepiqx/MERNIK-gnom` (`85ae1bc`) с пометкой **experimental, not deploy**.

Важно: v5.3 не «недособран». Оба артефакта содержат 500 тензоров
(5 семей × 5 фолдов × 3 сида + `mu`/`sd`). У v5 сеть `20→48→24→1`
(2 209 параметров/сеть, 166 675 всего, ~1.35 MB), у v5.3
`36→8→4→1` (337 параметров/сеть, 25 275 всего, ~258 KB). v5.3 меньше,
потому что скрытые слои уже в 6.5 раза, хотя вход шире (36 vs 20).
Более высокий family-mean OOF **+0.542** vs **+0.527** — за счёт входных
фич, а не за счёт размера сети.

### v5.3.1 NPZ-тесты (2026-11-13)

Оба варианта: те же 36 колонок v5.3, тот же pool, folds, seeds 7/8/9 и
1500 эпох, по 75 сетей. Пока только `.npz`, в HF не публиковались.

| dims | family mean OOF | overall OOF | параметров/сеть | файл |
|:---|---:|---:|---:|---:|
| `36→48→24→1` | +0.315 | +0.313 | 2 977 | 1.9 MB |
| `36→48→24→8→1` | **+0.609** | **+0.699** | 3 161 | 2.1 MB |

`36→48→24→1` — плохой вариант: узкое горло `24→1` и нестабильные сиды,
хуже v5.3. `36→48→24→8→1` — лучший kfold: по семьям lfm3 +0.760,
ling_moe +0.150, rl17 +0.826, rl4b +0.741, rl9b +0.570; все выше v5 и
v5.3. Strict LOMO для 5-слойного варианта (seeds 7/8/9): trunk **0.447**,
modelbias **0.434**, moeshared **0.168** против 0.380/0.405/0.168 у v5.3.
Формально выше, но прирост trunk всего +0.067 при MDE 0.086; ling_moe и
rl9b на LOMO нестабильны. Поэтому deploy не меняем и в HF не публикуем.
Файлы:
`gnom/artifacts/candidates/gnom_kfold_v531_36x48x24x1_2026-11-13.npz` и
`gnom/artifacts/candidates/gnom_kfold_v531_36x48x24x8x1_2026-11-13.npz`.

### Mellum в pool и combined-MoE (2026-11-13)

Просто добавить Mellum в 9-файловый pool недостаточно: per-family kfold
обучает каждую семью отдельно, поэтому ling_moe и остальные семьи не
меняются. v5.3 `36,8,4,1`: ling **+0.1289**, mellum **+0.2740**;
5-слойный `36,48,24,8,1`: ling **+0.1497**, mellum **+0.3163**. Family
mean по 6 семьям (+0.4976 / +0.5605) несравним с 5-семейным (+0.542).

Strict LOMO transfer на held-out ling_moe тоже не помогает:
без Mellum **−0.0489**, с Mellum **−0.0757** (seed mean 7/8/9).

Зато combined-MoE даёт сильный рост в grouped kfold: одна сеть на
fold/seed обучается на ling_moe + mellum_mtp, target z-скорее **по
train-фолду каждой семьи** (без утечки val-статистики), folds внутри
каждой семьи свои. 5-слойный `36→48→24→8→1`: ling **+0.3653**, mellum
**+0.5191**; тот же эксперимент с `36→8→4,1`: ling +0.2180, mellum
+0.3778. То есть 5-слойная сеть лучше и здесь; но это внутрисемейный
kfold, а не перенос на новую модель.

Strict LOMO combined-MoE (5-layer, per-training-family target-z, seeds
7/8/9) этого не подтверждает:

| held-out | train | rho | MDE |
|:---|:---|---:|---:|
| ling_moe | только Mellum | +0.0719 | 0.160 |
| ling_moe | все, без Mellum | +0.0225 | 0.160 |
| ling_moe | все, с Mellum | +0.0821 | 0.160 |
| mellum_mtp | только Ling | +0.1826 | 0.202 |
| mellum_mtp | все, без Ling | +0.1520 | 0.202 |
| mellum_mtp | все, с Ling | +0.2301 | 0.202 |

Добавление второй MoE-семьи даёт +0.060 на Ling и +0.078 на Mellum.
У Ling прирост ниже MDE и seed 7 отрицательный; у Mellum среднее выше
MDE, но сиды 0.050/0.259/0.382. Вывод: kfold-выигрыш combined-MoE —
внутрисемейный, на unseen MoE-модель он не переносится. В safetensors/HF
не пакуем; NPZ остаётся экспериментом.

Для сравнения 8/4 LOMO: Ling +0.163 (только Mellum), −0.027 (все без
Mellum), −0.030 (все с Mellum); Mellum +0.086/+0.086/+0.203. 5-layer
лучше для Ling на all-families и для Mellum с Ling, но хуже для прямого
Mellum→Ling; устойчивого преимущества 5-layer на LOMO нет.

NPZ (экспериментальный, не deploy):
`gnom/artifacts/candidates/gnom_kfold_v531_moe_ling_mellum_36x48x24x8x1_2026-11-13.npz`
— 443 KB, 5 folds × 3 seeds = 15 сетей, 3 161 параметров/сеть, 47 415
всего; OOF ling 0.3653 (per-seed 0.280/0.173/0.374), Mellum 0.5191
(0.368/0.377/0.513), family mean 0.4422. Для инференса нужны family-specific
`ymu`/`ysd`; на совершенно новую семью модель без калибровки target не
переносится. Логи: `/mnt/Vsio/hfwork/v531_moe_combined_npz.log`,
`moe_combined_kfold_foldz.log`, `ling_mellum_transfer.log`,
`combined_moe_lomo.log`.

## v5.4 — imatrix expert stats (2026-11-05, архив)

Схема `gnom-v5.4-exp`: 30 колонок v5.1 + 5 **imatrix-derived** expert
stats, **без** v5.3 layer-relative:

```
30 imatrix_expert_cv
31 imatrix_expert_entropy
32 imatrix_expert_top1_share
33 imatrix_expert_gini
34 imatrix_expert_max_mean
```

Файлы: `gnom/features/ling_full_2026-11-04_v54.npz` (реальные stats для
Ling) и `/tmp/opencode/v54pad_*.npz` (35 колонок для остальных семейств;
новые колонки фактически padding/нули). Builder в репозитории
отсутствует — эксперимент нельзя воспроизвести одной командой.

A/B, seeds 7/8/9, full v5.4 против masked-v5.4:

| exam | masked | full |
|:---|---:|---:|
| grouped kfold trunk | 0.584 | 0.591 |
| grouped kfold modelbias | 0.531 | 0.501 |
| strict LOMO trunk | 0.395 | 0.398 |
| strict LOMO modelbias | 0.391 | 0.305 |

Full v5.4 не даёт устойчивого выигрыша; modelbias заметно хуже. **Не
пакуем.** Если возвращаться — сначала восстановить builder и объяснить,
почему для dense-семейств новые колонки нулевые.

## Mellum KLD v2 — активный корпус (2026-11-06/07)

Старый `rl_reasoning_mini.raw` (343 prompts) дал 29 units + BASELINE;
его labels сохранены в
`/mnt/Vsio/assets/labels/mellum_mtp_q4_kld.jsonl` (30 строк) только для
истории. Старый prompt-only v0.2 не используется.

Новый корпус:

- `corpus/rl-reasoning-kld.raw` и `/mnt/Vsio/rl-reasoning-kld.raw`
- 277 prompts: general 99, webdev 91, code 75, cyber 6, threejs 6
- 682,544 B / 650,065 chars; SHA256
  `633b7d524de3a2232406ccb1c8633e92ecc4e258bdc533a63ba528d4b7b6529b`
- **188 chunks** при `c=1024` (старый корпус — 119)
- Three.js: 6 полных трасс с thinking + answer, IDs 5001–5006;
  reasoning 19–31k chars, answers 15–31k

Ref и baseline:

- Q8 ref: `/mnt/mixed/refs/ref_mellumq8_rlkld.dat`, 18 GB,
  PPL **11.2900** (старый ref 15.1108)
- BASELINE KLD нового корпуса: **0.040195** (старый 0.053506)
- `kld_max` вырос: 3.0667 → 4.4408; `kld_median` упал:
  0.019401 → 0.012712; `same_top` 0.89844 → 0.91632
- Это разные корпуса/ref; напрямую KLD не сравнивать. Для сравнения
  использовать `damage_kld` относительно своего BASELINE.

Sweep завершён 2026-11-09 08:09:

- labels: `/mnt/Vsio/assets/labels/mellum_mtp_q4_kld_rlkld.jsonl`,
  **197 строк = 196 units + BASELINE**, failures 0, SHA256
  `7df1e478841a034f69a7f2fae5c492f3248bf3b179783e6ed025c485fb9c63ed`
- 196 units = 28 слоёв × 7 типов; `damage_kld` не null, NaN нет
- log: `/mnt/Vsio/assets/labels/mellum_mtp_q4_kld_rlkld.log`
- features: `gnom/features/mellum_mtp_v53.npz` (224 tensors × 34)
- pool: `gnom/pool_mellum_rlkld_v53.json` (9 файлов; старый 8-файловый
  pool не изменён)
- mapping: **1361/1361 units, 1851/1851 tensors, censored 0**
- `ncmoe 1` на этой машине падал OOM (`no KLD in output`); `ncmoe 3`
  стабилен (7692/8192 MiB); `ncmoe 4` — fallback

### Результаты Mellum (seeds 7/8/9 mean)

| exam | trunk | modelbias | moeshared |
|:---|---:|---:|---:|
| strict LOMO, raw | 0.398 | 0.312 | 0.149 |
| strict LOMO, `--target-z` | 0.349 | 0.262 | 0.236 |
| grouped 5-fold, raw | 0.537 | 0.572 | 0.368 |
| grouped 5-fold, `--target-z` | 0.462 | 0.441 | 0.444 |

Mellum held-out (strict LOMO, mean seeds 7/8/9):

| variant | raw | `--target-z` |
|:---|---:|---:|
| trunk | 0.239 | 0.246 |
| modelbias | −0.073 | 0.146 |
| moeshared | 0.091 | **0.281** |
| timp | −0.303 | −0.303 |

Per-type, raw trunk on Mellum: `attn_output` **0.691** (stable),
dense 0.345, expert 0.103 (seed 8 уходит в −0.393); `ffn_down_exps`
−0.057, `ffn_gate_exps` −0.034, `ffn_up_exps` 0.133. `modelbias` на
экспертах положительный (`ffn_down` 0.086, `ffn_gate` 0.253,
`ffn_up` 0.210), но общий Mellum LOMO отрицательный. `moeshared`
raw: `ffn_up` 0.394, `ffn_gate` 0.200, `ffn_down` 0.074,
`attn_output` 0.614.

Rank (seed 7, 9-file pool): LOMO-acc **0.661** (bar 0.60 PASS),
Mellum per-model **0.68**. Regression trunk LOMO 0.391 (bar 0.45 FAIL).

Type-gated кандидат: `--target-z` trunk для attention + `--target-z`
`moeshared` для `is_expert`. Mellum LOMO **0.370** (seeds 0.498 / 0.341 /
0.270), expert 0.312, dense 0.378. 9-file mean **0.366** vs trunk 0.348;
старый 8-file 0.317 vs trunk 0.314 — на старом pool выигрыш в пределах
шума. Не пакуем; это кандидат на expert-side ensemble, не замена trunk.

Ling strict LOMO (9-file pool, `--target-z`, seeds 7/8/9): trunk **0.084**,
`moeshared` −0.029, gated **0.068**; raw trunk −0.025. На Ling routed
эксперты лучше у trunk (**0.077** vs `moeshared` 0.022), shared/ssm —
trunk 0.194 / 0.076. То есть type-gated **не универсален**: на Mellum он
помогает, на Ling — нет. Нужен family-aware routing или отказ от gated.

Вывод: добавление Mellum не даёт устойчивого regression-выигрыша
(trunk 0.398 vs старый 8-файловый 0.380, Δ ниже MDE 0.086;
modelbias хуже). Сигнал снова в основном `attn_output`/dense, не в
экспертах. `--target-z` оживляет `moeshared` на Mellum (0.281, все
seeds положительные), но общий regression bar не пройден. Deploy
остаётся `gnom_kfold_v5`. Кандидат без деплоя:
`gnom/artifacts/candidates/gnom_mellum_v53_seed7.npz`.

## Что уже пробовали и что не сработало

- v5.2 expert dispersion: 5 живых колонок дают слабый сигнал, full
  хуже masked на grouped kfold; router-колонки мертвы. Не пакуем.
- v5.3 layer-relative: направления смешанные, разницы ниже MDE. Не
  пакуем.
- v5.4 imatrix expert stats: modelbias хуже, builder отсутствует. Не
  пакуем.
- Raw names/hashes: within-model rank поднимается, cross-model — нет.
  Не возвращать.
- Model-level MoE-скаляры (`n_experts`, `active_ratio`, `ffn_ratio`):
  полезны как family-ID, но внутри Ling все юниты имеют одно значение.
  Для ранжирования бесполезны.
- `is_norm`/`is_mtp`: мертвы в текущем pool, потому что zero-cost pins
  вне labels. `is_router` мёртв без router-лейблов.
- Старый `moeshared` на некоторых фолдах падает:
  `ValueError: Cannot take a larger sample than population when
  replace is False` в `tinynet.train` (`rng.choice` для крошечного
  routed-кластера). Это размер кластера, а не свойство модели.
- `kfold_eval.py` раньше делал случайный split по строкам; для
  многотировых семейств это давало утечку. Теперь folds группируются по
  `gtags`.

## План Mellum → Gnom (статус)

1. **[done]** 196 units + BASELINE; failures 0, units ровно 196,
   `damage_kld` не null, mapping полный.
2. **[done]** features v5.3 с `--labels`:
   `gnom/features/mellum_mtp_v53.npz` (224 × 34).
3. **[done]** новый pool `gnom/pool_mellum_rlkld_v53.json`; старый
   8-файловый pool не мутирован.
4. **[done]** grouped 5-fold + strict LOMO, seeds 7/8/9, `timp`,
   per-type/dense/expert. Результаты выше.
5. **[no-pack]** устойчивого выигрыша нет; deploy остаётся
   `gnom_kfold_v5`. Кандидат `gnom/artifacts/candidates/gnom_mellum_v53_seed7.npz`
   не упакован.
6. **[next]** `--target-z` + `moeshared` на Mellum выглядит живым
   (0.281, все seeds > 0); проверить его как отдельный эксперт-вариант
   или часть rank/ensemble, не как замену trunk.
7. v5.4 не трогаем до восстановления builder; он не на критическом пути.

## Репро

```bash
# features v5.3 (34 cols; Mellum — обязательно с --labels)
python gnom/build_features.py --schema v53 \
  --model <model.gguf> --imatrix <imatrix.gguf> --labels <labels.jsonl> \
  --out gnom/features/<name>_v53.npz

# strict LOMO
python /tmp/opencode/run_gnom.py gnom/strict_lomo.py \
  --pool gnom/pool_fracture_lfm3_2026-11-04_v53.json \
  --metric damage_kld --seed 7

# grouped 5-fold
python /tmp/opencode/run_gnom.py gnom/kfold_eval.py \
  --pool gnom/pool_fracture_lfm3_2026-11-04_v53.json \
  --metric damage_kld --seed 7

# grouped 5-fold, target-z variant
python /tmp/opencode/run_gnom.py gnom/kfold_eval.py \
  --pool gnom/pool_mellum_rlkld_v53.json \
  --metric damage_kld --target-z --seed 7

# strict LOMO, Mellum 9-file pool
python /tmp/opencode/run_gnom.py gnom/strict_lomo.py \
  --pool gnom/pool_mellum_rlkld_v53.json \
  --metric damage_kld --target-z --seed 7

# Mellum features/pool — после завершения sweep
python gnom/build_features.py --schema v53 \
  --model /mnt/Vsio/Downloads/Mellum2.1-12B-A2.5B-Thinking-MTP-bf16.gguf \
  --imatrix /mnt/Vsio/Downloads/Mellum2.1-12B-A2.5B-Thinking-MTP-imatrix.gguf \
  --labels /mnt/Vsio/assets/labels/mellum_mtp_q4_kld_rlkld.jsonl \
  --out gnom/features/mellum_mtp_v53.npz
```

`/tmp/opencode/run_gnom.py` — обход shadowing: `/mnt/Vsio/MERNIK/gnom.py`
перекрывает package `gnom`. Прямой запуск `python gnom/kfold_eval.py`
падает с `ModuleNotFoundError: No module named 'gnom.train_gnom'`.

## Открытые вопросы

- v5.4 builder: восстанавливать или окончательно архивировать?
- Mellum в pool: девятый файл меняет состав grouped folds; для чистого
  экзамена на новую семью используем strict LOMO на Mellum, а старый
  8-файловый pool оставляем как исторический.
- Mellum LOMO на MoE: raw trunk тянет `attn_output`, эксперты нестабильны;
  `--target-z` + `moeshared` даёт 0.281 (все seeds > 0) — проверять как
  Mellum-specific expert-side вариант, не как замену trunk. На Ling
  type-gated проигрывает plain `--target-z` trunk (0.068 vs 0.084).
- `moeshared` на Mellum: может снова упасть на крошечном routed-кластере;
  нужен guard или явный skip.
- MTP/nextn: labels его не содержат; features могут содержать строки без
  labels. Не смешивать MTP-таргет с trunk-таргетом.
