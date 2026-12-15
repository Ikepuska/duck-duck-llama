# Kimi K3.1 Pro on SR950 Hyper v14.6

**Status (2026-12-14):** `Kimi-K3.1-Pro-General` — a **non-uniformly expert-pruned derivative of Moonshot's `2.8T` (`896` experts/layer) Kimi K3.1 Pro checkpoint** totaling **`1.758T` parameters** (`1.702T` routed experts + `56.7B` trunk/shared) while preserving the **exact same `~104–105B` active parameters per token** (`16` selected routed experts/layer; ~646 GiB mixed `MXFP4`/`Q3_K`/`Q2_K` experts + `Q6_K`/`Q8_0` trunk) — runs resident in 755 GiB DDR4 across four CPU sockets with 4-beam Markov-tree DSpark speculation using [`patches/llama.cpp-b13005-sr950-hyper-v14.6.patch`](../../patches/llama.cpp-b13005-sr950-hyper-v14.6.patch).

## Checkpoint provenance & GGUF metadata

Because Moonshot's full unpruned `2.8T` checkpoint (`896` routed experts across all 92 MoE layers) requires ~950+ GiB at this quantization mix and exceeds a 755 GiB RAM envelope, all Kimi K3.1 Pro measurements in this repository use the **expert-pruned `Kimi-K3.1-Pro-General`** 8-shard GGUF (`646 GiB` on disk). Inspected directly from shard 1 metadata:

- `general.architecture = kimi-k31`, `general.name = Kimi-K3.1-Pro-General`, `split.count = 8`, `split.tensors.count = 2693`
- `kimi-k31.block_count = 93` (layer `0` dense + 92 MoE layers), `kimi-k31.expert_used_count = 16`, `kimi-k31.expert_shared_count = 2`
- `kimi-k31.expert_count`: layer `0 = 0`; boundary layers `1, 2, 91, 92 = 896` (full unpruned); middle layers `3..90 = 536..616` (predominantly `536`, with up to `592–616` on selected mid/late layers)
- **Active compute equivalence:** because `expert_used_count = 16`, `embedding_length = 7168`, `expert_feed_forward_length = 3072`, and `block_count = 93` are unchanged, active FLOPs and per-token DRAM weight reads (`~104–105B` active parameters/token) match the full `2.8T` model; pruning changes total resident RAM capacity (`~950+ GiB → 646 GiB`), not active per-token compute.

## Architecture and bottlenecks on four CPU sockets

Kimi K3.1 Pro combines 92 MoE layers (60 middle KDA layers + 24 global DSA sparse-attention layers + 8 first/last boundary layers), cross-layer residual attention (`res_predot`), and 16 active routed experts per token across mixed `Q2_K`/`Q3_K`/`MXFP4` expert weights.

Four engine changes in SR950 Hyper v14.2–v14.5 determine its CPU throughput:
1. **Zero-spill L1-prepacked `Q2_K`/`Q3_K`/`NF4` kernels (`NR = 1..12`):** removed Port-0 `vpmulld` bottlenecks, inner-loop ZMM stack spills, and scattered pointer chasing (`+24%` to `+93%` silicon bandwidth on `Q2_K`/`Q3_K`, `+14.5%` to `+29.6%` on `NF4` trunk; all bit-exact `0.000e+00`).
2. **16× smaller `ffn_moe_out` PARTIAL AllReduce + `98304` 4-thread UPI ceiling + fused AVX-512 `moe_weighted_sum` (−2,944 graph nodes) + NUMA-replicated `res_predot`:** cut `meta_fused_reduce` **3.20×** on 1024-token prefill (`2,094 → 655 ms`) and held 394 decode collectives to **10.68 ms** (`25.5 µs`/call).
3. **10× transposed AVX-512 `LIGHTNING_INDEXER` + 4.7× sparse DSA `FA_GQA` column compaction:** cut `0 → 12,288` cumulative prefill **1.73×** and flattened `+2K` KV growth **8.0×**.
4. **Zero-AllReduce META TP LoRA linear delay:** runs low-rank (`r <= 64`) `AXIS_0` LoRA adapters under `--split-mode tensor` with **0 extra AllReduces** (394 exact) and `< 1 ms` overhead.

## Long-context prefill and decode scaling (Hyper v14.3 → v14.4)

Measured on the quiet four-socket host (`128K` `F16` KV cache, `--load-mode dio`, `nth = 15`/socket):

| Metric | Hyper v14.3 | Hyper v14.4 | Improvement |
| --- | ---: | ---: | ---: |
| Prefill `0 → 2,048` tokens | `63.09 s` (`32.46 tok/s`) | **`44.39 s` (`46.13 tok/s`)** | **+42.1% (`1.42×`)** |
| Prefill `4,096 → 6,144` chunk | `80.46 s` (`25.45 tok/s`) | **`49.23 s` (`41.60 tok/s`)** | **+63.4% (`1.63×`)** |
| Prefill `10,240 → 12,288` chunk | `108.60 s` (`18.86 tok/s`) | **`52.53 s` (`38.99 tok/s`)** | **+106.7% (`2.07×`)** |
| Cumulative `0 → 12,288` prefill | `511.88 s` (`24.01 tok/s`) | **`295.76 s` (`41.55 tok/s`)** | **+73.1% (`1.73×`)** |
| Long-context slope per `+2K` KV | `+9.10 s / 2K` | **`+1.15 s / 2K`** | **8.0× flatter** |
| Decode `LIGHTNING_INDEXER` (long ctx) | `87.81 ms` (`20.7K, nt=8`) | **`6.73 ms` (`13.6K, nt=4`)** | **~8.5× faster / tok-kv** |
| Decode `FLASH_ATTN_EXT` (long ctx) | `133.71 ms` (`20.7K, nt=8`) | **`31.56 ms` (`13.6K, nt=4`)** | **~4.2× faster** |

## Exact routing vs opt-in selective KDA expert pooling

In a speculative verify tree of `8` tokens, reading the union of 16 routed experts per token across all 92 layers is the primary decode-time limit. The engine provides an opt-in, runtime-configurable collaborative batch expert pool (`GGML_MOE_BATCH_POOL_CTL`) that is **disabled by default** in [`profiles/launch-kimi-k31-pro.sh`](../../profiles/launch-kimi-k31-pro.sh) so out-of-the-box runs preserve 100% exact per-token routing.

Measured on an uncontested host across a 3-prompt speed benchmark (`code_avx512`, `math_aime`, `sys_arch`) and an 11-task reasoning/science/coding proxy suite:

| Configuration | Engine | 3-prompt speed avg | 11-task suite avg | 11-task accuracy | Observations |
| --- | --- | ---: | ---: | ---: | --- |
| Exact routing (`pool=OFF, m=1.0`) | Hyper v14.2 / v14.4 | `~9.1 tok/s` | `9.41 tok/s` | **10/11 (90.9%)** | Exact baseline |
| `POOL 16/24 (anc=1, prot=6, ts=8, m=0.85)` | Hyper v14.2 | `~11.5 tok/s` | `~11.5 tok/s` | 8/11 | **Rejected:** token-0 anchor monopolized KDA slots, causing 2 code timeouts |
| `POOL 8/12 (anc=0, prot=4, ts=8, m=0.85)` | Hyper v14.2 | `~13.9 tok/s` | `14.19 tok/s` | 9–10/11 | **Rejected:** halving KDA experts degraded non-thinking prose fluency and acceptance (`21.4%`) |
| `POOL 12/16 (anc=0, prot=4, ppool=16, ts=8, m=0.80, p_min=0.25)` | Hyper v14.3 | **`15.41 tok/s`** (`25.63` code) | **`15.30 tok/s`** (peak `19.94`) | **10/11 (90.9%)** | Preserves all 16 experts on all 24 DSA layers + first/last 4 layers (32/92 full); shares 12 experts on 60 middle KDA layers |
| `POOL 12/16 (anc=0, prot=4, ppool=16, ts=8, m=0.80, p_min=0.25)` | **Hyper v14.4** | — | **`15.93 tok/s`** (peak `19.53`) | **10/11 (90.9%)** | Removes the `ts=10` compute cliff; exact routing mode also verified `10/11` |

On Hyper v14.3 (`POOL 12/16`, `nt = 8`), the full target forward pass measured **258.99 ms** (`91.7%` compute, `7.0%` barrier): `113.91 ms` trunk `MUL_MAT`, `81.46 ms` MoE `MUL_MAT_ID` (down from `152.9 ms` on v14.2), `17.25 ms` `meta_fused_reduce`, `7.82 ms` `GATED_DELTA_NET`, `4.58 ms` `res_predot`, `2.60 ms` `moe_weighted_sum`, plus `32 ms` DSpark (`290.9 ms`/step total). Hyper v14.4 further lowered decode `MUL_MAT` by **−8.5%** (`113.9 → 104.2 ms`) and `MUL_MAT_ID` by **−9.7%** (`81.5 → 73.6 ms`).

## Running it

Launch with [`profiles/launch-kimi-k31-pro.sh`](../../profiles/launch-kimi-k31-pro.sh):
- Default (`ENABLE_MOE_POOL=0`): exact routing and `tree_margin=1.0`.
- Opt-in pooling (`ENABLE_MOE_POOL=1`): writes the measured `12 16 4 0.78 0 0 0.00 16 0.00 0 16` config (`POOL 12/16`, `anc=0`, `prot=4`, `ppool=16`) and `tree_margin=0.80`.
- Because the model uses ~646 GiB across four NUMA nodes (~162 GiB/node), it must run alone on a 755 GiB host with `--load-mode dio` (`GGML_LOAD_EVICT_PAGECACHE=1`).

## Limits

- **Checkpoint scope:** measurements apply to the `1.758T` expert-pruned `Kimi-K3.1-Pro-General` derivative (`536–896` experts/layer), not the unpruned `2.8T` checkpoint (`896` experts on all 92 MoE layers, which requires >950 GiB RAM). Active parameters per token (`~104–105B`) are identical.
- The 11-task evaluation is an internal reasoning/science/coding regression proxy, not a full benchmark suite. Users requiring strict bit-for-bit token identity with exact routing should leave `ENABLE_MOE_POOL=0` and `tree_margin=1.0`.
- Commit `6a893d6` (included in `v14.5`) fixed a pre-existing bug where `moe_spec_pool_select_op` could run on 4-token prompt suffix chunks using stale speculative confidence from a prior request.
- Open prose with low draft acceptance remains bandwidth-bound (~7–10 tok/s) compared to structured coding (`25.63 tok/s` at `85.1%` acceptance).
