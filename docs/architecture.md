# Architecture

## Core contract

MERNIK sits between a source GGUF checkpoint and `llama-quantize`. It does not implement its own quantization or inference engine; llama.cpp applies the generated output. The `main.py` quantization flow reads model metadata + imatrix, not source tensor payloads; separate Gnom feature tools can read source weights. The pipeline is:

1. **Discover** tensor names, shapes, source types, model architecture, layer counts, MoE metadata, MTP metadata using `llama_inspect.read_model`, which runs `llama-quantize --dry-run` and parses llama.cpp output.
2. **Read imatrix** GGUF data with `imatrix_reader`, rebuild per-tensor importance, detect tied groups, infer which tensors the source checkpoint actually contains.
3. **Classify** each quantizable tensor or tied group into llama.cpp tiers under `--size`.
4. **Generate** `--tensor-type`, `--output-tensor-type`, `--token-embedding-type`, `--imatrix`, base type, output type.
5. **Dry-run** llama.cpp and compare intended assignments with actual per-tensor output and real size.
6. **Quantize** optionally, then optionally verify.

## Tier ladder

`constants.TIER_ORDER`, lowest to highest:

```text
IQ1_M
IQ2_XXS IQ2_XS IQ2_S
IQ3_XXS IQ3_S
IQ4_XS IQ4_NL Q4_K
Q5_K Q6_K Q8_0 F16
```

Unquantized **F32** tensors are outside this flexible ladder. Actual output can be F32, F16, F32/F16-pinned controls, `Q5_K` embeddings, F16 routers/MTP, or quantized tensor types depending on llama.cpp rules.

## Bottom-up allocation

Default `mse` / `smse` / `smape` / `gnom`, without `--top-down`:

- Source-compressible groups start at **Q4_K**; F32 tensors are pinned F32; rank-1/norms and selected controls are pinned; `FORCE_F32_TYPES` is pinned F32.
- If Q4_K does not fit `--size`, `allow_q3` permits lowering eligible floors to **IQ2_XXS**, then **IQ1_M**. `--dont-allow-q3` disables this. Only `ffn_gate`, `ffn_up`, `ffn_down`, `attn_output`, `ssm_out`, matching class entries, can take sub-Q4 fallback. (`IQ1_S` and `Q3_K` were removed from the ladder: IQ1_M dominates IQ1_S, and IQ3_S covers Q3_K's bitrate with imatrix/codebook gains — see Research notes.)
- A max-heap chooses upgrades by predicted gain per added MiB, multiplied by total group importance for non-Gnom modes. Gnom per-group predicted damage replaces MSE/SMAPE-style per-step model gain; bottom-up uses z-scored predictions, `--top-down` uses raw predicted damage.
- `CLASS_MAX_TIER` caps flexible classes at **Q8_0** (norms/F32 classes aside); output/token embeddings are separately Q5_K; MTP is F16; routers are F16.
- Tied groups share assignments and are priced as one group; K-quant MoE padding can affect actual bytes.
- **Polish slack** scans multi-rung reachable upgrades that no single next rung can absorb.

## `--pin-small`

`--pin-small N` default `N=5`; `--pin-small` alone `5`; `--pin-small 0` off. A source-compressible 2D tensor is protected outside the flexible budget if its original F16 payload `n_elements * 2 / 1048576` is **strictly `< N` MiB**. The pin tier defaults to **Q8_0** (since the 2026-12-30 build exam; `--pin-small-tier F16` restores the historical pins); Q8_0 keeps binary-quantizable tensors pinned but frees bytes for flexible upgrades, while tensors the binary keeps at F32 (rank-1/forced F32, and zaya1 router/conv tensors) stay at the historical F16 assignment. The check excludes tensors already pinned F32/F16, rank-1, output, token embeddings, routers, MTP; `--free-pins`, if enabled, disables. Applies in `optimal_classify` and `optimal_classify_topdown`. Total target still includes protected pins.

## Fixed pins

Always outside flexible budget unless `--free-pins` legacy mode removes selected pins:

- **F32 rank-1** tensors: norms, biases; llama.cpp does not quantize rank-1.
- **`FORCE_F32_TYPES`**: `ssm_conv1d`, `mhc_attn`, `mhc_ffn`, `ssm_alpha`, `ssm_beta`.
- **`FORCE_F32_TYPES` extras** are emitted explicitly because an explicit `--tensor-type` can otherwise bypass llama.cpp fallback.
- **MTP heads**, detected from `nextn_predict_layers`, `nextn`, or layers past physical `n_layers`, assigned F16.
- **Output + token embeddings**: `output`, `token_embd`, Q5_K, unless `--free-pins`.
- **MoE routers**: `ffn_gate_inp`, `exp_probs_b`, `ffn_gate_tid2eid`, F16, unless `--free-pins`.
- **SSM/mHC gates** `ssm_alpha`, `ssm_beta`, `mhc_attn`, `mhc_ffn`, F32; `ssm_conv1d`, F32.

`legacy_1d` reproduction can put rank-1 and `ssm_conv1d` back into flexible accounting, but llama.cpp still writes F32; preflight reports phantoms.

## `--top-down`

`optimal_classify_topdown` starts flexible tensors at F16, downgrades lowest loss-per-byte saved first, then runs mirrored upgrades and slack polish. Fixed pins/F32 remain outside. Per-group floors mirror bottom-up `_base_floor`; `--dont-allow-q3` changes floor eligibility; `allow_q3` can recursively lower extreme floors. `--pin-small` removes small tensors from the flexible set at `--pin-small-tier` (default Q8_0 since 2026-12-30; F16 via `--pin-small-tier F16`). `--size` still includes fixed costs.

## Sizing

`classifier._size_mib` uses `TIER_BPW`, `GGUF_OVERHEAD_FACTOR`, K-quant padded element counts, F32 for `F32`, actual F32 pricing for protected F32. `compute_stats`, real `llama-quantize --dry-run`, and `preflight.audit` compare intended vs actual. Llama.cpp can saturate below `--size`; MERNIK prints blocking classes, mismatch counts, unassigned tensors, real BPW/MiB when available. `--strict-preflight` aborts mismatches; `--no-preflight` skips. Final hard check rejects if `stats["total_mib"] > --size`.

## Architecture support

There is **no supported-architecture list and no hand-maintained tensor-name table for model discovery**. If llama.cpp can `llama-quantize --dry-run` the file, MERNIK can allocate it; if llama.cpp cannot, MERNIK cannot invent a tensor inventory. Requirements are llama.cpp-compatible GGUF, source tensors, imatrix entries matching actual tensor names, and output tensor types supported by the chosen llama.cpp binary.

Supported llama.cpp metadata is derived generally:

- `general.architecture`
- `<arch>.block_count`
- `<arch>.expert_count`
- `<arch>.expert_feed_forward_length`
- `<arch>.nextn_predict_layers`
- tensor shapes + source types + names
- llama.cpp-reported output type restrictions

MoE padding uses `expert_feed_forward_length`, `expert_count`, `*_exps`. Hybrid attention/recurrent blocks are discovered from actual tensor names. `sensenova_loop` requires a llama.cpp fork; `bailingmoe3_loop` requires a patched llama.cpp checkout or equivalent; `qwen35`, `bailingmoe3`, `mellum`, `spark2_5`, `k2-horizon`, `llama`, `nanbeige`, `minicpm5_moe`, and other model-specific archs work when llama.cpp exposes them. Examples tested are not a whitelist.

Custom llama.cpp forks work by passing `--llama.cpp /path/to/fork`, or by pointing `LLAMA_QUANTIZE` at the fork's `llama-quantize`. `--llama.cpp` discovers `llama-quantize`, `llama-perplexity`, `llama-server` under checkout / `build` / `build/bin`, or accepts a checkout root, build directory, `build/bin`, or binary itself. MERNIK consumes that binary's dry-run output rather than assuming upstream names. `FORCE_F32_TYPES`, router protections, output protections, MTP rules are safe pins only if the binary honors them; preflight reveals disagreement.

## Related allocators

- [Gnom](gnom.md) — learned per-group damage.
- `scripts/waterfill.py` — discrete rate-distortion prototype reusing tied groups/pins; `D_i(t)=G_i 2^{-alpha (b_t-b0_i)}`, Q4_K floor, F16 ceiling, `alpha=2.4`, greedy tail. Not default. Packed Gnom artifacts do not change `--netpred` JSON format.
- `SMSE`, `SMAPE`, `MSE` — baseline lenses.
- [LEGACY.md](../LEGACY.md) — archived modes.

## Evaluation artifacts

Every real dry-run can write `--dump-alloc`. Real output checking uses llama.cpp output, not MERNIK's internal estimates. Result claims must carry number + date + source; KLD/PPL does not equal capability; per-model verdicts are not cross-family rankings.
