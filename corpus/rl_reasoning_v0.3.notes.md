# RL Reasoning v0.3 — working notes

_Update this file after every significant step so work does not restart from scratch after compaction._

## Goal
Build a new calibration `.raw` corpus of **~1.8–2.0 MB UTF-8** (quality over quantity):
- `corpus/rl_reasoning_v0.3.raw`
- `corpus/rl_reasoning_v0.3.meta.json`
- builder script `scripts/build_rl_reasoning_v03.py`

Originally planned record format (the shipped format changed later — see "Final format decision"):
```
=== RL/<tag> #<id> ===
[system]
...
[user]
...
[assistant thinking]
...
[assistant answer]
...
```
Main tags: `RL/code`, `RL/science`, `RL/general`. Language/domain/source go into meta.
Do not use `[think]`/`<Thought>`/`<output>` in the body. Do not touch other people's uncommitted files. Old corpora are for format/comparison only; do not reuse their chunks.

## Rules and decisions
- Python: `python3` with `pyarrow` installed (the build was run inside a project virtualenv that provides it).
- In shell heredocs the `[think]`/`[/think]` tags can be eaten by the shell — build them in Python via `chr(60)`.
- Do not include `HuggingFaceH4/Multilingual-Thinking`: mostly only the analysis was translated; user/final are often English.
- `lightblue/reasoning-multilingual-R1-Llama-70B-train` is the main multilingual source. Selection: `think_fluency=5`, `answer_correctness=5`, `is_valid_think/is_valid_res/prompt_think_lang_correct=True`, language among the 13 targets (RU, FR, DE, ES, IT, PT, UK, PL, NL, CZ, EL, RO, SV). Answer = `response`; cut `[think]...[/think]` into thinking and the remainder into answer. User = `translated_prompt`. Still eyeball language/code quality.
- `russian_reasoning` — selective only: clean Russian math/science/logic/code. Cut `<Thought>`/`<output>`; do NOT include its system prompt (it mandates the deprecated tags). Lots of machine-translation garbage and unit-test-only code.
- `ccore` ThreeJS/GLB — 7 verified scenes (see below), full reasoning + answer.
- Main parquet `${MERNIK_DATA_ROOT}/Downloads/train-00000-of-00001.parquet`: 10051 rows, fields `id,source,domain,prompt,reasoning,solution,difficulty`; all verified. Use `reasoning` and `solution` directly. Filter out `reconstruct/recall/known BigCodeBench/standard solution` phrasing at the start of reasoning.
- Science: prioritize biology/chemistry/medicine/materials/Earth science plus physics/math. Exclude qualitative questions where the prompt demands "only bare numerical value" and the answer conflicts with that; exclude broken conditions / dubious options.
- Count size in UTF-8 bytes, not characters (Russian/Ukrainian ~x2).

## Sources and artifacts
- Main parquet: `${MERNIK_DATA_ROOT}/Downloads/train-00000-of-00001.parquet`
- Lightblue: `${MERNIK_DATA_ROOT}/Downloads/rl_reasoning_v0.3_src/lightblue_r1_multilingual/data/train-00000-of-00001.parquet` (2477 rows)
- Russian reasoning: `${MERNIK_DATA_ROOT}/Downloads/rl_reasoning_v0.3_src/russian_reasoning/data/train-00000-of-00002.parquet` (file0, 73523 rows; file1 is mostly simple arithmetic)
- Ccore:
  - scenes: `ccore_threejs_scenes/data/validation-00000.parquet`, `train-00001.parquet`
  - glb: `ccore_threejs_glb_assets/data/train-00000.parquet`, `train-00001.parquet`
- Helper reports in `/tmp/opencode/`:
  - `lightblue_compact.txt` (1159 lines, all languages with indices)
  - `science_clean_compact.txt` (596 lines)
  - `code_candidates_compact.txt` (1797)
  - `general_compact.txt` (318)
  - `sci_bio_candidates.txt` (122 — main science/bio/chem candidates)
  - `ru_science.txt`, `ru_code.txt`, `ru_code2.txt`, `ru_candidates.txt`
- Old reference scripts: `scripts/build_rl_reasoning_kld.py`, `scripts/build_rl_reasoning_v02.py`.
- Old corpora: `corpus/rl_reasoning_v0.2.raw` (343 records, 516729 B), `corpus/rl-reasoning-kld.raw`.

## The 7 verified ccore scenes (include all)
1. `scene-001468` — CO2 molecule — `ccore_threejs_scenes/data/validation-00000.parquet` idx 144 (r=13766, a=15245, ~29560 B)
2. `scene-001538` — salt crystal cube — `ccore_threejs_scenes/data/train-00001.parquet` idx 364 (r=12398, a=15711, ~28436 B)
3. `scene-001577` — branching red coral — same file idx 403 (r=14794, a=10643, ~25843 B)
4. `scene-001676` — small bar magnet — same file idx 502 (r=13482, a=12338, ~26134 B)
5. `scene-001704` — bamboo knitting needles — same file idx 530 (r=16821, a=16017, ~33167 B)
6. `asset-000038` — pine tree — `ccore_threejs_glb_assets/data/train-00000.parquet` idx 33 (r=13380, a=14816, ~28618 B)
7. `asset-000657` — wooden fence module — `ccore_threejs_glb_assets/data/train-00001.parquet` idx 59 (r=14735, a=15663, ~30844 B)

Total ~202.6 KB. All have system+user+assistant reasoning/content; the answer ends with a closing ``` fence.

## Already selected / verified

### Main science (clean, good candidates)
- `of10k_002322` NH4Cl pH (INTELLECT, numerical, r=522 s=1015 q=360) — good.
- `of10k_002368` blood H2CO3/NaHCO3 pH — verify/include.
- `of10k_002503` glutamine pH — verify/include.
- `of10k_008425` polymer MWD strength/impact — verify/include.
- `of10k_005066` COVID fluctuation research plan (r=5081/s=14033) — strong research-plan candidate.
- SuperGPQA: `167` math integral, `170` nuclear reaction (caution: at the end it admits it did not derive 9.89 MeV), `177` thermo air expansion, `179` Millikan oil drop, `187` Newton friction, `191` MSK, `195` shuffle, `196` elastic collision, `199` surface tension. `178`, `184` have ambiguous options — skip.
- SuperGPQA science/bio/chem from `sci_bio_candidates.txt`: `5293` polymer chemistry, `5348` electrostatic precipitator, `5371` reaction engineering, `5374` Mg diffusion MgO, `5376` V2O5 reduction, `5379` irrigation/wheat, `5394` benzene/isopentane, `5408` heat exchanger, `5422` atomic shielding, `5428` polymer activation energy, `5443` Maxwell polymer, `5454` metallurgy solution, `5465` Al Gibbs, `5471` HCl octanol dodecanol, `5482` gold seawater, `5497` homogeneous nucleation, `8389` voltage-gated channels (verify), `8408` polymer thermal degradation, `8411` sulfuric acid flue gas, `8417` atmosphere layers, `8438` cell electrical model, `8457` antibiotic PK, `8462` Li battery, `8470` butane fuel cell, `8477` H-R diagram, `8504` elastomer force, `8565` Goldman equation (options may be broken — verify), `8567` Li binding energy, `8606` PET density, `8716` biomembrane model, `8769` protein diffusion in cell, `8792` BCC iron carburizing, `8924` ideal rubber, `8945` planet solar constant.
- INTELLECT science clean ones: `2283` kVp (empirical rule, debatable), `2285` plate efficiency (empirical formula, OK), `2291` 14C deep ocean renewal time (good), `2304` determinant roots (solution admits a typo in the condition — exclude), `2322` NH4Cl pH (good), `2341` van der Waals cv (qualitative, boxes c_v(T) — OK), `2343` Stokes shift (qualitative with a number — exclude), `2346` SQL Server branches (not science), `2349` T4 lysozyme (exclude), `2350` spanning trees induction (borderline), `2363` steam turbine effectiveness (good), `2366` surface diffusion coefficient (verify), `2369` Gaussian beam resonator (verify), `2376` board tester Markov chain (good), `2392` Li cross-section (verify), `2397` parity game complexity (verify), `2398` refrigerator COP proof (good), `2399` heating air tubes (verify), `2406` polynomial eval binary tree, `2407` delta potential phase shift, `2416` neutron emission/capture, `2421` methane tank cooling (good), `2422` X-ray tube alloy, `2438` hydrogenation heat (qualitative? verify), `2442` Pratylenchus (exclude), `2451` Pd alloy critical cooling, `2454` phosphorus carius (numerical, good), `2456` ester hydrolysis tanks, `2474` Ac227 decay yield, `2476` pion cross sections, `2478` playlist probability, `2486` Ca double ionization, `2488` acute respiratory acidosis (exclude), `2495` copper shell water, `2505` CO2 ideal gas error (good), `2506` ellipse circumference (verify), `2509` Reynolds analogy, `2529` speed of sound program (no temperature — exclude), `2531` roll contact length (good), `2539` DNA mass (verify).
- Rejected earlier: `of10k_002281, 002306, 002325, 002386, 002440, 005293, 005514, 005370, 008389, 008565, 008438, 008473, 008769, 008924`, plus `000169, 000184, 000190, 002454, 002496, 002507`.

### Main code (candidates by source)
- `SciCode`: 109, 110, 111, 112, 113, 114, 115, 118, 119, 120, 121, 126, 127, 135, 137, 140, 141, 144, 145, 146, 150, 152, 154, 155, 166.
- `codeforces >=2400/2500`: 3223 Rest In The Shades, 3230 Session in BSU, 3231 X-mouse, 3236 Maximum Reduction, 3238 Security (3200), 3239 Ray in the tube, 3242 Hyperspace Highways, 3250 The Shortest Statement, 3252 Refactoring, 3254 Tree and XOR, 3255 Jellyfish Nightmare (24 KB), 3267, 3270, 3272... Caution: the reasoning sometimes says "I recognize this as Codeforces ...".
- `drkernel` 1210 rows, median ~20 KB; pick 4–6 different tasks (229–256 etc.).
- `kernelbot` (GPUMODE helion) 213 rows, average ~31 KB; 1–2.
- `Terminal-Lego-15k`: 338 rows, 499+; 2–3 different ones.
- `bigcodebench`: 701 total, 189 clean, median 2.8 KB; pick 4–6 without recall phrases.
- `SWE-bench_Verified` / `SWE-rebench` / `Multi-SWE`: many (indices above); pick 3–5 across languages (Python/Rust/Go/TS/Java/C++).
- `arvo-cybergym`: 2718, 2719, 2722, 2723, 2724, 2725 etc.; pick 2–3.
- `pareto_frontier_ai_research` (general domain but code): 6325–6333 (RMSNorm, attention, GRPO, OPD, MoE, Newton-Schulz, Gated DeltaNet, GQA, speculative accept).

### Main general
- `anti_sycophancy_truth_under_pressure`: 6803–6850 (0.999..., irrationals, no_grad, CUDA shared memory, MD5 salt, LoRA rank, mutable default, Bayes medical test, orbit zero gravity, cosine LR, asyncio, continuous non-diff, etc.). Pick 4–6 different topics.
- `or-bench`: 7187–7500+ many topics; pick 3–5 safe/substantive ones.
- `SelfAware`: 7502–7591, epistemic calibration; pick 3–5.
- `HaluBench`: 6851–6958 (context + question); 2–3 is fine.
- `long_context_active_dag_bfs`: 228 rows ~122 KB each; one long-context record is possible but verify quality.
- `neon_epistemic_abstention`: 6758+ — short abstentions; 2 is fine.

### Lightblue (13 languages)
Clean by flags: RU 91, FR 81, DE 38, ES 105, IT 99, PT 101, UK 93, PL 82, NL 72, CZ 86, EL 89, RO 98, SV 98. Full compact list — `/tmp/opencode/lightblue_compact.txt`. Russian/Ukrainian bytes ~x2. For each language pick 3–5 (code + math/science/logic). Verified good examples:
- RU: 1293 C# listener, 1299 JS alternative, 1320 random list, 1322 C code explanation, 1323 BeautifulSoup, 1334 password validation, 1346 dictionary brute force, 1368 JS empty array, 1315 nn.embedding, 1354 anagrams, 1349 spiral matrix; non-code 1281 Sagittarius A*, 1287 logic, 1290 modular arithmetic, 1292 books, 1294 apples, 1297 ODE growth, 1302 bipartite, 1311 penalty game, 1312 potassium+water, 1330 drug delivery, 1336 std dev, 1341 aces probability, 1345 wave equation, 1356 duopoly.
- FR: 821 Python shellscript, 840 C++ binary tree, 847 CSV Python, 855 JS sum, 871 intersection, 822 algebra, 823 inequality, 825 logic, 826 DFS cycle.
- DE: 784 Python rewrite, 792 C selection sort, 796 Go reverse words, 802 C condition var.
- ES: 904 Java sort, 907 seq2seq, 909 Sudoku heuristic, 924 pandas, 903 inheritance, 906 modular arithmetic, 908 parallelogram.
- IT: 1112 SQL demographics, 1115 R Fahrenheit, 1116 bash files, 1117 planar graph, 1109 ODE, 1111 trig identities, 1113 Hamiltonian.
- PT: 1007 algebra, 1010 linear transform, 1012 triangle area, 1011 binary tree vs list, 1009 linear transform R2.
- UK: 405 Python custom type, 409 longest word, 410 generator squares, 411 binomial, 414 Fibonacci, 421 ODE, 407 prisoner's dilemma.
- PL: 1458 balanced tree leaves, 1459 break-even, 1460 Fibonacci population, 1461 Fourier PDE, 1466 rotation matrix; avoid 1462 sky color.
- NL: 1210 Euler paths, 1211 list contains, 1212 isosceles height, 1213 4-color, 1214 subtraction.
- CZ: 1372 right triangle tangent, 1373 replace string, 1374 gifts, 1376 logic rain, 1377 MySQL, 1378 JS word count, 1379 vector scenario, 1380 span, 1381 Python evens.
- EL: 597 vector angle, 599 std dev, 600 quadratic roots, 602 list to dict, 605 Linux services.
- RO: 685 Python even generator, 686 mod of series, 688 PDE normal form, 689 transitivity, 690 permutation, 691 A*, 708 hexagon, 718 Euclid GCD, 726 Bayes.
- SV: 497 equation system, 538 SQL avg price, 566 mitosis/meiosis; see compact for the rest.

### Russian reasoning
Verified science/math/logic candidates in file0: `173` allusion, `493` acid rain/marble, `527` molecular gastronomy, `535` book combinatorics, `1004` modular arithmetic, `1048` sentence fragment, `1076` physical changes, `1130` chemical changes, `1140` animal combinatorics, `2022` cells/equator, `2705` photons/wavelength, `3626` salt solutions, `3849` bacteria, `4036` venous blood, `4481` binomial square, `4926` Mars calendar; also checked: `2533, 2788, 2942, 2987, 3205, 3444, 3482, 3532, 3553, 3578, 3656, 3765, 4627, 4775, 4806, 5048, 5212, 5221, 5602, 5724, 5745, 5825`.
- Bad translations/corrupted: 1387, 1919, 2196 — exclude.
- Code candidates (many are unit-test-only, verify!): 48190 type hints, 48193 anagrams, 48730 Fibonacci memo, 48756 sci notation, 48767 min prime, 48772 combine lists, 48785 list to dict, 48800 Lucas, 48821 pairs sum mod3, 48831 DFS, 48892 comprehension, 48899 duplicate tuples, 48933 four sum, 48945 remove by index, 48950 remove chars, 48972 random string, 48981 GCD, 48991 prime set.

## Build plan
1. Freeze explicit lists (source_index/row_id) in `scripts/build_rl_reasoning_v03.py`.
2. The script reads sources, extracts fields, strips tags, checks language/format/duplicates, assigns ids (e.g. from 4001 or 5001), writes `.raw` + `.meta.json` (tag, language, domain, source, original id/index, lengths, sha256).
3. Target size ~1.9–2.0 MB; adjust record counts after the first run.
4. Verify: UTF-8 size, line/tag counts, markers, absence of `<Thought>`, `<output>`, `[think]`/`[/think]`, empty fields, broken UTF-8; print stats by language/source/tag.
5. Update this file after the build.

## Final format decision (after user question)
Pipeline inspection showed: `.raw` is consumed only as a token stream by
`llama-imatrix -f` / `llama-perplexity`; there is no parser for
`[assistant thinking]` and similar markers in the repo. The
`=== RL/... #id ===` headers are used by the A/B split
(`prepare_rl_split.py`, see docs/gptq-build.md) and are stripped before
capture. Therefore:
- **`corpus/rl_reasoning_v0.3.raw` — PRIMARY, minimal markers:** the `===`
  header is kept; the body is user + thinking + answer separated by blank
  lines; the repeated synthetic `[system]` was removed (~79 KB of identical
  text); the unique system prompt of the 7 ccore scenes is merged into the
  start of user.
- **`corpus/rl_reasoning_v0.3.readable.raw`** — the same selection (273
  records) but with explicit
  `[system]/[user]/[assistant thinking]/[assistant answer]` sections and
  synthetic systems — the "ultra-readable" version, kept just in case.
- **`corpus/rl_reasoning_v0.3.jsonl`** — 273 full structured records
  (system/user/thinking/answer + meta + clean-block sha); every primary
  `.raw` block is byte-reconstructible from the JSONL (verified).
- **`corpus/rl_reasoning_v0.3.meta.json`** — stats, sha of all artifacts,
  selection lists, source provenance, per-record sha/lengths.

## Ordering / shuffle (chunk diversity)
The records are NOT grouped by tag in the shipped file. The builder applies a
deterministic **stratified round-robin** (`stratified_order`, seed
`rl-reasoning-v0.3|stratified-tag-language|v1`):
- within each tag, records are grouped by language, shuffled inside each
  language, then dealt one-per-language per round (so each tag queue is
  language-balanced);
- the three tag queues are then dealt one record per non-empty tag per outer
  round, with the tag order shuffled each round.

This guarantees a diverse prefix for streamed consumers such as
`llama-imatrix --chunks 32` (which only reads a limited number of chunks):
the first ~16 records / ~64 KB already contain all three tags and ~11
languages; the first 128 KB cover all 14 languages. If chunks are sampled
evenly across the whole file instead, the interleaved order still spreads
tags/languages better than tag grouping. Use `--order grouped` to reproduce
the old tag-sorted layout. The order seed/method is recorded in
`meta.json -> order`.

## Path portability (public repo)
No machine-specific absolute path is hardcoded in the script or committed
artifacts (`grep Vsio` over the six files returns 0 matches). Source parquet
location resolves in order: `--downloads <dir>`, `$MERNIK_DOWNLOADS`,
`$MERNIK_DATA_ROOT/Downloads`, then `<repo>/Downloads`; missing files raise a
clear error. `meta.json` source keys are paths relative to the downloads root.
The runtime error may print the machine's actual repo path, but nothing
personal is stored in the files.

## Final build (273 records)
- Primary `.raw`: **1,946,371 B** (1.856 MiB), inside the 1.8–2.0 MB target window.
- Readable `.raw`: 2,044,965 B; JSONL: 2,181,304 B; meta ~181 KB.
- Tags (records / primary bytes): code 110 / 1,296,595 B (~67%),
  science 125 / 524,171 B (~27%), general 38 / 125,060 B (~6%).
- Languages: en 160, ru 42 (22 russian_reasoning + 20 lightblue), fr 9, cs 9,
  ro 9, de 4, and el/es/it/nl/pl/pt/sv/uk 5 each; 14 languages total.
- Sources: main parquet 153 records (code groups: SciCode 9, CF 7,
  drkernel 14, SWE/Multi-SWE 7, cybergym 4, kernelbot 3, bigcode 6,
  terminal 2, pareto 8 = 60; science 63; general 30), ccore 7,
  lightblue 91, russian_reasoning 22.
- Tag × language matrix: code — en 67 + multilingual 43; science — en 63 +
  multilingual 62; general — en 30 + multilingual 8.
- Recall-heavy records replaced: CF 3223 removed; SWE 9471/9484/9564 →
  Multi-SWE 98/103 + Django 9481; bigcode 7633/7650/7744 → 7645/7653/7677.
- Added for size/balance: drkernel 240, 273; SciCode 119;
  LB RU 1299, 1302, 1341, 1356; RU reasoning 3205 (general), 4627, 5745 (science).
- Validation passed: headers 7001–7273 sequential in both raw files; the
  primary raw has no section-marker lines; readable has the exact 4-section
  order; no `<Thought>/<output>/<think>/[think]`; no duplicates; file hashes
  and all 273 block hashes match meta; JSONL parses and reconstructs the
  primary byte-for-byte.
- The script is idempotent:
  `MERNIK_DATA_ROOT=<dir containing Downloads/> python3 scripts/build_rl_reasoning_v03.py`
  (or set `MERNIK_DOWNLOADS` directly; `--dry-run` prints the report only,
  `--downloads <dir>` overrides the source directory, `--order grouped`
  restores the old tag-grouped layout). No machine-specific absolute paths are
  hardcoded.

## Current status
- DONE: `scripts/build_rl_reasoning_v03.py`, `corpus/rl_reasoning_v0.3.raw`,
  `corpus/rl_reasoning_v0.3.readable.raw`, `corpus/rl_reasoning_v0.3.jsonl`,
  `corpus/rl_reasoning_v0.3.meta.json`.
- User instruction: do NOT commit the scripts yet (and no git commit was made).
- Optional next step (not required): run `llama-imatrix`/KLD on the new
  primary corpus or perform the header-based A/B split.
