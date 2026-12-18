# DeepSeek-V4.1-Flash (`1017` and `1214`) on SR950 Hyper v15.4

**Status (2026-12-17):** full-checkpoint CPU inference with lossless native `MXFP4` experts, `--ple` Engram (`Q5_K`), vision projector, **`256K` (`262,144`) native lossless `f16` KV cache (`0.80 GiB` total)**, persistent NVMe KV snapshots (`--slot-save-path`, `< 1 s` restore for `53.7K` tokens), fused zero-AllReduce META TP LoRA, and physically calibrated 4-beam Markov-tree DSpark runs on the four-socket Xeon host using [`patches/llama.cpp-b13005-sr950-hyper-v15.4.patch`](../../patches/llama.cpp-b13005-sr950-hyper-v15.4.patch). This supersedes the earlier September 2026 short-context native prototype recorded in [DeepSeek-V4.1-Flash (historical)](deepseek-v41.md).

## Model stack and memory layout

Measured checkpoint stack (`DeepSeek-V4.1-Flash-1214`, GGUF-verified `748.49B` total parameters = `551.88B` trunk + MoE experts + `196.61B` Engram table, `16B` active; ~412 GiB on disk, ~398 GiB resident including KV cache and co-resident small model headroom on 755 GiB RAM):

- **Main GGUF:** `UD-Q4_K_XL` (277.5 GiB) — keeps routed MoE experts in lossless native `MXFP4` (`GGML_CPU_NF_EXPS=0`) and trunk/attention in `Q8_0` (repacked to Hadamard-256 `NF4-prepk` at load via `GGML_CPU_NF_TRUNK=nf4`, `GGML_CPU_NF_OUTPUT=nf4`).
- **Engram per-layer embeddings (`--ple`):** `Q5_K` (125.9 GiB). **Important:** do not use `MXFP8` `--ple` files with upstream `llama.cpp` `b13005` — ggml type 43 collides with `F8_E4M3` and fails or corrupts lookup; use `Q5_K`, `Q6_K`, or `IQ4_NL`. [`tools/check_gguf.py`](../../tools/check_gguf.py) checks for and refuses this mismatch before launch.
- **Speculative drafter:** matching `dspark-DeepSeek-V4.1-Flash-1214` (`Q8_0` or `BF16`, 7.9 GiB). Hyper v14.5 repacks `BF16` `fc.weight` (150 MiB → 40 MiB) and `joint_proj.weight` to `NF4-prepk` on load while keeping `markov_w1.weight` un-repacked for `ggml_get_rows`.
- **Vision projector:** `mmproj-BF16.gguf` (0.91 GiB).
- **`256K` lossless `f16` KV cache footprint:** Because DeepSeek-V4.1 uses `sliding_window=128`, `head_count_kv=1` (`512` KV + `128` Indexer K = `640` FP16), and only 4 KV source layers (`[2, 8, 14]` at `ratio=2`, `[20]` at `ratio=1`), full lossless `f16` KV + Indexer cache costs only **`3.125 KiB/token`** — just **`0.80 GiB` at `262,144` tokens** (`256K` native context!).
- **NUMA balance:** balanced across all four sockets (`88.5 / 95.0 / 87.0 / 89.4 GiB` per node on the 755 GiB host, leaving ~347 GiB available even at `256K` context + 16 GiB RAM prompt cache).

## Measured progression on `DeepSeek-V4.1-Flash-1017` (Hyper v8 → v13.1)

Controlled progression with lossless `MXFP4` experts and strictly exact (`tree_margin = 1.0`) 2-beam Markov-tree DSpark speculation (`--max-tokens 3072`, cold zero-cache prompts):

| Engine revision | Target forward pass | 4-domain uncached bench | 16-task cold reasoning/code suite |
| --- | ---: | ---: | --- |
| Hyper v8 (`Q8_0` KV, `MXFP4`) | `128.23 ms` (`nt=4`) | `17.55 tok/s` | — |
| Hyper v9 (`F16` KV, `FA_GQA`, 64-aligned `576×4` split) | `108.98 ms` (`nt=4`) | `18.87 tok/s` | — |
| Hyper v10 (+ MT `REPEAT`/`CPY`/`CONCAT`) | `~92 ms` (`nt=4`) | `22.31 tok/s` | — (5/5 quick check @ `26.95 tok/s`) |
| Hyper v11 (lossy `NF3` experts — **abandoned**) | `79.99 ms` (`nt=4`) | — | Draft acceptance dropped `59.7% → 50.8%` |
| **Hyper v13.1** (lossless `MXFP4`, 3D `NF4`, zero-copy `two_seg` `FA_GQA`, fused `hc_mixes`, exact 2-beam tree `ts=6, m=1.0`) | **`74.89 ms` (`nt=5`)** | **`28.08 tok/s`** (`code 33.22`) | **15/16 (93.8%) @ `34.00 tok/s` mean** (`69.5%` acceptance, 9,300 generated tokens) |

## Measured results on `DeepSeek-V4.1-Flash-1214` (Hyper v14.4 → v14.6)

Measured live on the four-socket Xeon host (lossless `MXFP4` experts, `Q5_K` `--ple`, `F16` KV cache, strictly exact `tree_margin=1.0` DSpark):

| Workload / context depth | Hyper v14.4 (`6a893d6`) | Hyper v14.5 (`939c062`) | Notes |
| --- | ---: | ---: | --- |
| Prefill (`2K` / `2.7K` / `3.8K` / `8.2K` prompt) | `179.2 / — / — / 166.4 tok/s` | **`— / 175.5 / 177.0 / 157.2 tok/s`** | Single-stream, `ubatch = 1024` |
| Prefill (`28.5K` context) | **121.9 tok/s** | — | Multi-turn KV reuse verified (`98.7%` hit rate) |
| Cold sustained code generation (`cache=0`, `384` tok) | `36.04 tok/s` (`71.6%` acc) | **`44.73 tok/s`** (`74.4%` acc) | **+24.1%** from 4-beam DSpark + `fc.weight` `NF4-prepk` |
| Cold code generation w/ zero-AllReduce LoRA (`cache=0`) | — | **`42.28 tok/s`** | `41.1` vs `41.3 t/s` prefill (0% prefill overhead) |
| Parallel tool calling (`2` calls in `1` turn) | `36.52 tok/s` (`73.7%` acc) | **`44.99 tok/s`** (`70.8%` acc) | **+23.2%** |
| Warm suffix n-gram + 4-beam DSpark (`cache=0`, `384` tok) | — | **`59.21 tok/s`** (**`57.42`** w/ LoRA) | `79.3%` acceptance |
| `<think>` reasoning / prose decode | `32.70 tok/s` @ `9.5K` | **`29.16–31.07 tok/s`** (`<think>`) / **`25.93`** prose | Strictly exact `tree_margin=1.0` |

**Hyper v14.5 & v14.6 kernel upgrades (`939c062` → `ad737ff`):**
- **Hyper v14.5 (`939c062`):** L1-prepacked zero-spill `MXFP4_x16` and `Q8_0_x16` up to `NR = 12` (`gemm_wmax2 = 12`, `2.0×–2.4×` fewer prefill DRAM weight loads; verified across `84,864/84,864` nonzero outputs with `0` mismatches in [`tools/test_hyper_v145_x16.cpp`](../../tools/test_hyper_v145_x16.cpp), and independently reproduced on a Xeon Platinum 8573C); `BF16 → NF4-prepk` fix for DSpark `fc.weight` (`150 MiB → 40 MiB`) and `joint_proj.weight`; 4-beam strictly exact (`tree_margin=1.0`) DSpark default.
- **Hyper v14.6 (`ad737ff`):**
  - Fixed `GGML_CPU_X16_MOE_TILE_BATCH` clamping in `forward_mul_mat_id_act` (`512 → 256` instead of silently falling back to `64`), boosting 15-core `MXFP4` `k=5120` gate+up prefill by **+50.2%** (`2,601 → 3,907 GOPS`, `86.5 GB/s`).
  - Tuned `MXFP4_x16` / `Q8_0_x16` stack auto-prepack threshold to `nc >= (NR <= 5 ? 64 : 128)`, boosting 15-core `chunk=64` decode/verify tiles by **+6.0% to +18.8%** (`2,549 → 2,832 GOPS` at `NR=10`).
  - Extended `NF4-prepk` to 3D `MUL_MAT` (`ne12 > 1`, `GGML_CPU_NF_PREPK_3D=1`) for 64-head `attn_v_b` / `attn_output_a`, and completed zero-spill `Q4_K`/`Q5_K`/`Q6_K` VNNI kernels (`288/288` nonzero bit-exact cases in [`tools/test_hyper_v146_x16.cpp`](../../tools/test_hyper_v146_x16.cpp)).
  - Deployed live on `DeepSeek-V4.1-Flash-1214`, serving multi-turn agent traffic at **34.1–43.4 tok/s** (`mean len = 5.1–7.31`) and **135.8–175.1 tok/s** prefill.

**Hyper v14.7 – v15.4 engineering upgrades (`e0b5ed1` → v15.4):**
- **Hyper v14.7 – v14.9:** shared-`ypk` dual `gate+up` GEMM across all 7 `x16` formats, once-per-op `Q8_0`/`MXFP4` dense `prepk`, `16`-column `NF4-prepk` (`6,346 GOPS`) & `MXFP4_x16`/`Q8_0_x16` (`NR=1..16`, `522,240/522,240` nonzero bit-exact), adaptive balanced MoE `2×288` tiling, and 4-branch 3D MoE Zero-AllReduce META TP LoRA (`46.33 tok/s` cold C++20 LRU coding, `74.01 tok/s` warm, `33.80 tok/s` at 5.4K w/ 122-site 3D-MoE LoRA).
- **Hyper v15.0:** zero-copy indexed two-segment sparse prefill `FA_GQA` (`4.35×–4.64×` at 16K–32K, `O(1)` scaling) + 4-socket head-sharded `LIGHTNING_INDEXER` (`32→8` heads/socket) + cached FP16 candidate-block pre-mask (`4.07×` 32K decode, `2.47×` 32K prefill) — lifted matched `53,157`-token cold prefill `130.1 → 188.54 tok/s` (`+44.9%`, `203.93 tok/s` peak, `5.82×` flatter slope) and `53K` decode `24.85 → 30.34 tok/s` (`+22.1%`).
- **Hyper v15.1 (`256K` native lossless `f16` KV + 12 lossless kernel/fusion/speculation upgrades, verified across `25/25` cases in [`tools/test_hyper_v151_kernels.cpp`](../../tools/test_hyper_v151_kernels.cpp)):**
  - `65.8×` 15-thread AVX-512 `POOL_1D` max-pool stride=8 (`0.757 → 0.019 ms` live at `86K`), `7.9×–10.5×` group-parallel striped radix exact `TOP_K` (`3.615 → 0.875 ms` live at `86K`), zero-cast F16 sparse decode gather (`-40` barriers/step, `1.45 → 0.51 ms`), `4.2×–5.1×` fused 15-thread low-rank LoRA (`-240` barriers/step, `3.25 → 0.67 ms` live), `4.2×–7.1×` exact AVX-512 `ROPE`/`ROPE_BACK`, unified fused `RMS_NORM + W_T[K,32] hc_f16` (decode + prefill, `10×` less prefill DRAM traffic), `2.1×` 16-row-interleaved exact BF16 router SGEMM + balanced K-split decode, token-parallel non-temporal `DSV4_HC_POST`/`PRE`, split-gate/up + 2D prefill `x16` load balancing, `65,536`-token DSpark suffix n-gram window, and Dinkelbach `best_k=0` with physical MoE `cost_alpha = 0.20/0.22` (`tree_margin=1.0`).
  - **Live `256K`-window production results (rank-2 LoRA active, `temp=1.0`, `tree_margin=1.0`):** `0 → 76,585` cold prefill in `445.4 s` (`171.96 tok/s` cumulative w/ LoRA); `nt=4` decode step **`71.26 ms` at `86K` context w/ LoRA** (`-320` barriers/step via `694` fused skips, virtually flat vs `71.10 ms` at `2K` stock); physical MoE `0.20/0.22` DSpark calibration lifted live `88.9K`-context generation from **`19.9 → 35.40 tok/s`** sustained over `8,026` tokens (`74.6%` exact acceptance, `mean len = 4.71`, **`61.9 tok/s`** bursts) and sustained **`23.44–27.44 tok/s`** past **`109K` context**.
- **Hyper v15.2 – v15.3 (verified across `13/13` silicon cases in [`tools/test_hyper_v153_kernels.cpp`](../../tools/test_hyper_v153_kernels.cpp) + full v15.1/v15.0/v14.5 regression suite):**
  - **v15.2 K-outer L2-tiled `LIGHTNING_INDEXER` prefill:** replaces token-tiled `TB=4` (which re-read and re-transposed `32–64 MiB` of `K_idx` `128–512×/layer`) with K-outer cyclic scheduling, adaptive L2-sized `Q` tiling (`TB_OUTER` up to `128`), and reverse causal scan (`1.33×–1.81×` faster at 128K, `0` bitwise mismatches across 16.6M floats, `max_err <= 1.90e-6`).
  - **v15.3 16-head AVX-512 `two_seg_idx` sparse prefill FlashAttention (`GGML_CPU_FA_GQA_H16=1`):** transposes `Q[16, DK]` once per token, L1D-blocks `Q @ K^T` (`d0+=64`), computes zero-horizontal-op 16-head online softmax over 64-key batches, and prefetches `kbuf` in `P @ V` (`1.35×–1.36×` on 15 cores: `25.68 → 18.92 ms`, `max_abs <= 3.35e-8`; decode `two_seg` stays on `fa_gqa_f16_block` after empirical A/B showed zero benefit on tiny decode tiles).
  - **v15.3 flat contiguous 3D + 4×-unrolled AVX-512 + K-split `RMS_NORM` (`1.92×` on 3D `q_norm`, `0.00e+00` error)** and **contiguous non-temporal `_mm512_stream_ps` `moe_weighted_sum_op` (`1.74×` live at 44K: `112.8 → 64.7 ms`)**.
  - **Live matched 4-socket full-model results (`temp=0.0`, `n_ctx=262144`):** cold `5.4K` prefill **`234.1 → 238.9 tok/s`** (`+2.1%`), `42.2K`-context prefill (`37,793` new + `4,424` cached) **`228.2 → 231.9 tok/s`** (`-2.9%` drop across 38K tokens, `100%` needle accuracy, `31.65 tok/s` decode @ `42K`), and live 44K `1,024`-token prefill ubatch dropped **`4,497.2 → 4,417.9 ms`** (`ffn_moe_out` `112.8 → 64.7 ms`, `meta_fused_reduce` `147.1 → 137.4 ms`, `FLASH_ATTN_EXT` `746.0 → 726.0 ms`, `RMS_NORM` `244.2 → 230.4 ms`).
- **Hyper v15.4 (fused `MUL_MAT_ID(ffn_down_exps) + moe_weighted_sum` & verified persistent NVMe KV snapshots, `7/7` cases in [`tools/test_hyper_v154_moe_down.cpp`](../../tools/test_hyper_v154_moe_down.cpp)):**
  - Eliminates the `120 MiB/layer` intermediate `[5120, 6, 1024]` tensor (`14.4 GiB` DRAM RFO+read per 1,024-tok prefill ubatch) and `40` barriers/step (`fused_skips: 454 → 494`) via parallel once-per-expert `MXFP4` `ypk` packing (`10×` fewer packs), L2-resident (`<= 768 KiB`) accumulators + non-temporal `_mm512_stream_ps` write-out, and in-register AVX-512 weighted FMA epilogues (`ggml_gemm_{prepk,ptrs}_mxfp4_x16_q8_0_wadd`) — **`1.20×–1.22×`** on 15-core `nt=1024` prefill (`13.04 → 10.72 ms`, `max_abs = 2.38e-7`) and **`1.16×–1.23×`** bit-exact (`0.00e+00`) on `nt=5` speculative verify (`0.424 → 0.345 ms`), safely bypassing 3D MoE LoRAs via `ggml_can_fuse_subgraph` while fusing 2D LoRAs cleanly.
  - **Live 4-socket full-model results (`temp=0.0`, `n_ctx=262144`):** `CUSTOM:ffn_moe_out` eliminated (`40 → 0` calls) with `F+1:MUL_MAT_ID:ffn_down_exps` running all 40 fused layers in **`429.9 ms`** (`-68.0 ms`/ubatch vs v15.3 `497.9 ms`, `-116.1 ms` vs v15.2 `546.0 ms`); cold **`51,546`-token** prefill averaged **`227.82 tok/s`** (**`235.14 tok/s`** at `32.8K`, `needle32k = True`, `+20.8%` over v15.0's `188.54 tok/s` at 53K); cold C++20 codegen hit **`43.76 tok/s`** stock and **`61.27 tok/s`** with abliterated LoRA (`82.8%` acc); warm `53.7K`-ctx decode hit **`38.84 tok/s`** (`58.17 ms` `nt=2` step).
  - **Persistent NVMe KV snapshots (`SLOT_SAVE_PATH` / `--slot-save-path`):** verified live saving **`53,725` tokens** (`206.6 MiB`) in **`217.4 ms`**, erasing slot 0, restoring in **`994.0 ms`**, and achieving **`cache_n = 53,662` (`99.9%` true prefill skip, `227×` faster than cold prefill)** with exact needle recall.

## Running it

Build `llama-server` from `b13005` + [`patches/llama.cpp-b13005-sr950-hyper-v15.4.patch`](../../patches/llama.cpp-b13005-sr950-hyper-v15.4.patch) (see [`patches/README.md`](../../patches/README.md#sr950-hyper-v154-llamacpp-b13005-sr950-hyper-v154patch)), validate files with `--check`, and launch via [`profiles/launch-deepseek-v41-flash-1214.sh`](../../profiles/launch-deepseek-v41-flash-1214.sh) (defaults to `CTX_SIZE=262144`, `GGML_CPU_FUSED_MOE_DOWN=1`, `0.20/0.22` exact DSpark, and optional `SLOT_SAVE_PATH` for persistent NVMe KV snapshots).

## Limits

- At `44K+` context on DDR4-2400, sparse `two_seg_idx` prefill becomes DRAM-bandwidth bound on the 27–54 MiB compressed KV cache, so the `1.35×–1.36×` L3-hot compute speedup narrows to `-20.1 ms` (`2.7%`) in live 44K `FLASH_ATTN_EXT` while `ffn_moe_out` NT stores (`1.74×`) and flat `RMS_NORM` carry the remaining `-62 ms`/ubatch win; modern DDR5 EPYC/Xeon hosts with 2–4× higher DRAM bandwidth will realize a larger share of the kernel speedup.
- Quality evidence on the `UD-Q4_K_XL` lossless `MXFP4` + `NF4-prepk` trunk configuration includes the `16/16` (`100%`) AA proxy and the audited 40-task unsaturated 3-way public benchmark study (`17/40` = `42.5%`, beating lossless Ergo 1.1T `12/40` and pruned Kimi `7/40`; [full study](../../benchmarks/lossless-mxfp4-vs-pruned-q2k-20261215.md)); full-scale Terminal-Bench / OSWorld runs have not yet been executed locally.
- Using a `1017` DSpark draft model against the `1214` target hurts acceptance; always match the drafter checkpoint revision to the target.
- Optional low-rank LoRA adapters (`LORA_SPEC=/path/to/adapter.gguf:1.0`) execute with zero extra AllReduces via META TP linear delay (`r <= 64`) and fused 15-thread AVX-512 single-barrier execution (`r <= 16, nt <= 16`).
