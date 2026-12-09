# Evaluation

MERNIK separates **allocation signals** from **verdicts**. Better PPL or better intrinsic score per MiB can motivate a build; it does not automatically prove capability preservation.

## Two rings

| Ring | Measurements | Use |
|:--|:--|:--|
| Fast / allocator | PPL canary, cheap per-decision scores, KLD labels for ranking damage, imatrix | Choose allocations; iterate; **not final certification**. |
| Slow / verdict | KLD full-model fidelity, HumanEval (`HE`), HumanEval+ (`HE+`), GPQA where used, output empty count, paired duels, provenance | Certify or kill a release; compare arms at same size/model/harness/protocol. |

**Rules:**

- PPL is a **canary**, never a result by itself; it can saturate, sharpen, disagree with KLD/capability, or improve while KLD/capability worsens.
- KLD checks distance from unquantized reference logits over a fixed corpus, chunks, context, seed, attention settings. Blind spots include long context, instruction drift, tool formats; KLD ≠ capability.
- Capability scores don't steer allocation; allocator scores don't certify.
- **Verdicts travel with minimum detectable effect.** At `n=164`, roughly 8–10 tasks is resolution; differences of 5 are direction, not rank. SD ~5.9, two-run SD ~8.3, MDE ~8–10; don't quote inside noise as a win. Paired McNemar duels are preferred; `scripts/duel.py` refuses cross-harness comparisons.
- **Cross-family verdicts are void**; same model, same harness, same protocol, same budget, matched MiB. Within-model KLD vs PPL can disagree; KLD wins allocator arguments when metrics disagree.
- **Censored units are not imputed.** Empty completions are recorded separately; terminal `damage=null`, `retryable=false` records are excluded. Empty count can be a separate decisiveness axis but needs correction / caveat.
- Every claim needs number + date + source. No crown inside noise; preservation doesn't mean ranking #1 unless significant.
- Results are per model / per artifact; `MERNIK-Fracture` and model HF cards carry family tables; root README stays short.

## Fidelity protocol (KLD + PPL)

Typical KLD comparison against same unquantized BF16/F16 reference:

```bash
llama-perplexity -m MODEL.gguf -f wiki.test.raw -c 1024 -b 128 --seed 7
llama-perplexity -m MODEL.gguf -f wiki.test.raw -c 1024 -b 128 --seed 7 \
  --kl-divergence --kl-divergence-base REF.dat
```

Create reference logits on the unquantized base with `--save-all-logits`; compare quantized artifacts against that reference. Corpus/chunks/context/seed/Flash-Attention must match. Reference protocols seen in measured results include wiki test, 302 chunks, `-c 1024 -b 128`, `wiki.test.raw`; other cards specify their own. Don't mix reference tiers (Q8 vs BF16) or corpora without measuring offset. Report full KLD where available, not only mean: Mean KLD, Median KLD, Maximum KLD, 99.9% KLD, 99.0% KLD, 95.0% KLD, 90.0% KLD, Minimum KLD, Mean Δp, 99.9% Δp, 99.0% Δp, 95.0% Δp, 90.0% Δp, RMS Δp, Same top p. Some llama.cpp versions print extra columns; record what was actually measured.

## HumanEval / HumanEval+ (`HE`, `HE+`)

Slow-ring verification:

```bash
python main.py ... --output M-MERNIK.gguf --run --verify he
python main.py --output M-MERNIK.gguf --verify all
```

Manual / reproduction runner:

```bash
llama-server -m MODEL.gguf --port 28082 -ngl 99 -c 8192 --jinja --log-disable
```

```bash
export HUMANEVAL_SERVE_MODEL=/path/to/MODEL.gguf
export HUMANEVAL_OUT=eval_results/humaneval_mytag.jsonl
export HE_TEMP=1.0 HE_TOP_P=0.95 HE_TOP_K=20 HE_MIN_P=0.0
export HE_PRESENCE=0.0 HE_REPEAT=1.0 HE_MAX_TOKENS=2048
export HE_CTX=8192
python scripts/run_humaneval.py
evalplus.evaluate humaneval --samples eval_results/humaneval_mytag.jsonl
```

If `HUMANEVAL_SERVE_MODEL` is set, `scripts/run_humaneval.py` can serve, run 164 tasks, kill its server, write `.meta.json`. If a server is already on port `28082`, it uses `HUMANEVAL_SERVER`, default `http://127.0.0.1:28082`, and never kills foreign server. Preflight `/health`, watchdog, chunked `HE_CHUNK`, `HE_CTX`, fresh server per chunks, `--cache-ram 0`, stitching are available for long runs. **Chunking changes sampling context only if recorded; keep protocol constant across arms.** `HE_CHUNK="start,count"`. `--cache-ram 0` avoids prompt-cache RAM growth for distinct tasks.

Default protocol (`protocol.py`, overridable with `HE_*`):

```text
temperature=1.0 top_p=0.95 top_k=20 min_p=0.0
presence_penalty=0.0 repetition_penalty=1.0 max_tokens=2048
server: llama-server -ngl 99 -c 8192 --jinja --log-disable
```

Family-specific recipes (thinking models, K2, Spark, MiMo, Mellum, etc.) are not cross-family rulers unless a card explicitly says so. `presence_penalty=1.5` can break thinking templates; `0.0` is MERNIK protocol. `max_tokens=2048` may truncate some thinking models; don't silently compare truncated arms.

### Greedy reproducibility

Temperature `0` batteries can be certificates rather than draws **for observed HumanEval determinism on tested model**, but remember logits can depend on batch composition. `scripts/run_humaneval.py` still writes `.meta.json`, `protocol.LEDGER`, results `_results.jsonl`, EvalPlus `base_status` vs runner `passed` can differ ~0.5pp harness gap. Keep protocol + runner + EvalPlus version pinned.

## GPQA / other verify

`--verify gpqa` runs `scripts/gpqa_duel.py`; `--verify all` runs GPQA + HumanEval. GPQA recognition diagnostics (`scripts/gpqa_duel.py`) first-token P(letter), top-30, no CoT; don't confuse recognition score with full GPQA. Sampling/family restrictions still apply. Busy GPU ports abort; no stealing foreign batteries.

## Provenance / reproducibility

- `.meta.json` sidecar records model path, SHA256, git sha, source, serving, sampling, timestamps, counts; `protocol.write_meta`.
- `protocol.LEDGER` `batteries.jsonl`, `scripts/manifest.py`, `scripts/ledger.py` report; `scripts/duel.py` arbitrates. Nothing outside significant duels certifies.
- `scripts/audit_tiers.py` reads actual tensor types in GGUF, per-tier counts / bytes, per-layer, largest tensors; verify allocation, don't infer from logs.
- `--dump-alloc`, preflight reports, `llama-quantize` dry-run show intended vs actual. `tests/test_geometry` checks geometry when source model exists; `tests/test_expect` checks map gating; `tests/test_provenance` checks sidecar + manifest; run `python tests/test_expect.py`, `python tests/test_provenance.py`, `python tests/test_geometry.py`.
- `sensenova_verification.json`, `eval_results`, `provenance`, `SENSENOVA_LOOP.md`, `ORNITH.md`, `MIMO.md`, `RINIQ-NEXT.md`, `FUSION.md`, `README-ZOO.md`, `SAGA.md`, `DIARY.md` hold worked examples / lab evidence.

## Reference results

Curated published results live on per-model Hugging Face cards and lab notes; root README does not duplicate every table. Links include [NeoHorse](https://huggingface.co/wepiqx/NeoHorse-1-9B-MERNIK-GGUF), [OxCoder](https://huggingface.co/wepiqx/OxCoder-9B-MERNIK-GGUF), [RINIQ](https://huggingface.co/wepiqx/RINIQ-GGUF), [RINIQ-NEXT](https://huggingface.co/wepiqx/RINIQ-NEXT-GGUF), [MiMo](https://huggingface.co/wepiqx/MiMo-V2.6-Distill-Qwen-9B-GGUF-MERNIK), [Mellum](https://huggingface.co/wepiqx/Mellum2.1-12B-A2.5B-Thinking-MERNIK-GGUF), [SenseNova](https://huggingface.co/wepiqx/SenseNova-Loop-9B-MERNIK-GGUF), [SenseNova Preview](https://huggingface.co/wepiqx/SenseNova-Loop-9B-Preview-MERNIK-GGUF).
