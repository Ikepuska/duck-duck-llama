# SR950 Hyper v15.4 Environment Variable & Runtime Control Reference

This reference documents the primary runtime knobs exposed by [`patches/llama.cpp-b13005-sr950-hyper-v15.4.patch`](../patches/llama.cpp-b13005-sr950-hyper-v15.4.patch) against upstream `ggml-org/llama.cpp` `b13005`. All experimental optimizations are opt-in or cleanly toggleable via environment variables so stock `llama.cpp` behavior stays intact when disabled.

For ready-to-run combinations, see the launchers in [`profiles/`](../profiles/README.md).

---

## 1. Multi-Socket NUMA Backend & Collectives

| Variable | Recommended value | Effect |
| --- | --- | --- |
| `GGML_CPU_NUMA_DEVICES` | `1` | Exposes Linux NUMA nodes as independent `CPU-NUMA0`, `CPU-NUMA1`, ... devices with strict `mbind()` memory locality and pinned per-socket worker pools. |
| `GGML_CPU_NUMA_THREADS` | `cores_per_socket - 1` (e.g. `15` on 16C) | Physical worker threads **per NUMA node** (not total). Leaving 1 core/socket free prevents OS barrier preemption. |
| `GGML_CPU_NUMA_POLL` | `100` | Spin-poll budget before yielding; v14.4 adds adaptive `sched_yield` past 8,192 spins (~400 µs) to avoid burning cycles on long kernel tails. |
| `GGML_CPU_NUMA_REPACK` | `1` | Enables on-load repacking inside NUMA-bound device buffers so repacked weights stay local to each socket. |
| `GGML_CPU_NUMA_DIRECT_ALLREDUCE` | `1` | Enables direct host-memory F32 cross-socket AllReduce instead of generic copy-through buffers. |
| `GGML_CPU_NUMA_FUSED_REDUCE` | `1` | Uses the fused multi-socket reduction kernel (`meta_fused_reduce`). |
| `GGML_CPU_NUMA_MERGE_REDUCE` | `1` | Merges consecutive compatible cross-socket reductions and enables delayed `ffn_moe_out` PARTIAL reduction (16× fewer bytes on MoE) and zero-AllReduce META TP LoRA linear delay. |
| `GGML_CPU_NUMA_FUSED_REDUCE_SINGLE_MAX_ELEMENTS` | `98304` | Maximum float element count kept on the 4-thread fused reduction path (raised from `65536` to cover Kimi `[7168, 12] = 86,016` without 8-thread UPI contention). |
| `GGML_META_REDUCE_NT` | `1` | Uses non-temporal streaming stores for remote socket copies during cross-socket AllReduce. |
| `GGML_META_F18` | `2` | Enables thread-free small graph-input uploads and fast META dispatch paths. |
| `GGML_LOAD_EVICT_PAGECACHE` | `1` | Hints the kernel (`posix_fadvise`) to evict model file pages from the Linux page cache after loading into NUMA buffers, preventing OOM on large checkpoints. |

---

## 2. AVX-512 VNNI `x16` Kernels & L1 Activation Prepacking

All `x16` kernels below are verified bit-exact (`max_diff = 0.000e+00`) against single-column `ggml_gemv_*_x16_q8_0`.

| Variable | Recommended value | Effect |
| --- | --- | --- |
| `GGML_CPU_X16_MXFP4`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` | `1` | Enables the AVX-512 VNNI 16-row repacked kernels for each quantization format. Hyper v14.5–v14.6 expand **all** formats (`MXFP4`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`) to zero-inner-loop-spill L1-prepacked `NR=1..12` (`gemm_wmax2=12`). |
| `GGML_CPU_X16_GEMM` | `1` | Enables multi-column (`NR > 1`) GEMM dispatch during speculative verification and prefill instead of looping single-column GEMVs. |
| `GGML_CPU_X16_ATTN3D` | `1` | Enables 3D tensor repacking for batched attention projections (`attn_output_a`, etc.). |
| `GGML_CPU_X16_PREFETCH` | `1` | Enables 4 KiB page-crossing `_MM_HINT_T1` software prefetching on routed MoE streams. |
| `GGML_CPU_NF_PREPK` / `GGML_CPU_NF_PREPK_3D` | `1` / `1` | Once-per-matmul L1 activation prepacking (`ypk/b0/b1/dx`) for zero-spill `NF4`/`NF3` kernels (v14.8 unlocks `NR=1..16` / `gemm_wmax2=16` on `NF4`, `+15.1–25.7%` on 15 cores); `NF_PREPK_3D` (v14.6, default on) extends prepacking to 3D batched attention (`ne12 > 1`). |
| `GGML_CPU_Q8K_PREPK` / `GGML_CPU_Q8K_PREPK_DENSE` | `1` / `1` | Shared once-per-op L1 activation buffer for `Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K` kernels; `Q8K_PREPK_DENSE` (v14.6, default on) covers dense `MUL_MAT`, gated-FFN, and sibling projections. |
| `GGML_CPU_Q8_0_PREPK_DENSE` | `1` | Once-per-op zero-false-sharing 16-block-tiled L1 activation prepacking (`ypk`/`yb_pk`/`yd_pk`, `40 B/block`) for `Q8_0` and `MXFP4` dense `MUL_MAT` (2D & 3D), fused gated-FFN, and sibling projections (v14.7, default on). |
| `GGML_CPU_X16_DUAL_GEMM` | `1` | Shared-`ypk` fused dual `gate+up` GEMM across all 7 `x16` formats (`MXFP4`, `Q8_0`, `Q2_K`..`Q6_K`) in `MUL_MAT_ID_ACT` and fallback `MUL_MAT_ACT`, packing L1 `ypk` once for both `gate_w` and `up_w` (v14.7, default on). |
| `GGML_CPU_X16_CHUNK_MAX` / `GGML_CPU_X16_CHUNK_MAX_BATCH` | `32` or `64` / `64` | Row chunking granularity per thread for decode and prefill (`32` for DeepSeek/Qwen4, `64` for Kimi). |
| `GGML_CPU_X16_MOE_TILE_DECODE` / `GGML_CPU_X16_MOE_TILE_BATCH` / `GGML_CPU_X16_MOE_ADAPTIVE_TILE` | `64` / `512` / `1` | Output-row tiling for `MUL_MAT_ID` routed experts on decode and prefill batches; `MOE_ADAPTIVE_TILE` (v14.8, default on) picks the largest balanced tile `<= 288` keeping `>= 4 * nth` work items on `n_tokens >= 2` (`DSV4.1` `576 → 2×288`, `Kimi` `512 → 2×256`). |
| `GGML_MP_CPU_CTL` | `0x2007` | Bitmask enabling fused AVX-512 activations/MoE ops and multi-pass dispatch fast paths. |
| `GGML_MP_ROUTER_BF16` / `GGML_CPU_ROUTER_BF16_X16` | `1` / `1` (default on) | Stores exact-BF16 router weights (`ffn_gate_inp`) in 16-row-interleaved layout (`[nr0/16, K, 16]`, Hyper v15.1): K-unrolled balanced K-split decode (`1.06×` single-core `nt=1`, zero-skew `120 = 8×15` on 15 cores) and zero-barrier L1-blocked `32×8` `{1to16}` AVX-512 SGEMM prefill (`2.10×` faster). |
| `GGML_CPU_X16_ACT_SPLIT` / `GGML_CPU_X16_MM_BALANCED` / `GGML_CPU_X16_PREFILL_2D` | `1` / `1` / `1` (default on) | Hyper v15.1 bit-exact (`0.000e+00`) load-balancing: splits gate+up across `nth` threads on small decode `shexp` (`+19%` on 15 cores), statically balances multi-plane decode `MUL_MAT` (`attn_output_a` `+13%`), and dynamically 2D-tiles `(row_chunk, col_part)` on prefill (`n1 >= 64`) to eliminate `BARR_MS` tail skew. |

---

## 3. On-Load Hadamard-256 `NF4` Working-Set Compression

| Variable | Recommended value | Effect |
| --- | --- | --- |
| `GGML_CPU_NF_TRUNK` | `nf4` | Repacks dense attention/shared-FFN trunk tensors to Hadamard-256 `NF4` (4.25 bpw) at load time. Avoid `nf3` on Cascade Lake (slower at `NR=10` due to 3-bit unpack overhead). |
| `GGML_CPU_NF_OUTPUT` | `nf4` | Repacks the output/LM-head projection to `NF4-prepk`. |
| `GGML_CPU_NF_DSPARK` | `nf4` | Repacks DSpark drafter matrices (including `BF16` `fc.weight` 150 → 40 MiB and `joint_proj.weight` in v14.5, while leaving `markov_w1.weight` untouched for `ggml_get_rows`). |
| `GGML_CPU_NF_INCLUDE_Q8` | `1` | Allows `Q8_0` trunk/output/DSpark tensors to participate in `NF4` repacking. |
| `GGML_CPU_NF_EXPS` | **`0`** (keep off!) | Controls routed MoE expert `NF` repacking. **Keep `0`** to preserve 100% lossless native `MXFP4`/`Q2_K`/`Q3_K` experts (`nf3` on DeepSeek-V4.1 experts dropped draft acceptance `59.7% → 50.8%`). |

---

## 4. Sparse Attention, Split-KV `FA_GQA`, Indexer & Fused Model Ops

| Variable | Recommended value | Effect |
| --- | --- | --- |
| `GGML_CPU_FA_GQA` | `2` | Enables F32-accumulated grouped-query split-KV CPU flash attention (up to 14× faster on verify batches, cutting FP16 accumulation error `4e-2 → 1e-6`). |
| `GGML_CPU_FA_GQA_VIS` | `1` | Enables visibility-mask fast skipping in `FA_GQA`. |
| `GGML_CPU_FA_GQA_PACKED` / `GGML_CPU_FA_GQA_KBLOCK` | `1` / `1` | Enables L1-blocked and register-transposed K tiles inside `FA_GQA`. |
| `GGML_CPU_FA_GQA_FUSED` / `GGML_CPU_FA_GQA_FUSED_MIN_KV` | `3` / `64` | Fused softmax + V accumulation path when KV length ≥ 64. |
| `GGML_CPU_FA_GQA_TWO_SEG` | `1` | Zero-copy two-segment shared-raw `FA_GQA` for DeepSeek-V4.1 hybrid sliding+global caches (eliminates 38 `REPEAT` + 38 `CONCAT` nodes). |
| `GGML_CPU_FA_GQA_TWO_SEG_IDX` | `1` | Indexed two-segment sparse prefill `FA_GQA` (`ggml_flash_attn_ext_two_seg_idx`, Hyper v15.0): caches per-`topk_src` sorted indices (`8×` vs `38×`) and gathers directly from strided F16 `comp_all`, cutting 16K–32K sparse prefill `4.35×–4.64×` with flat $O(1)$ scaling. |
| `GGML_CPU_FA_GQA_H16` | `1` (default on) | 16-head vectorized AVX-512 kernel (`fa_gqa_h16_apply_tile64`, Hyper v15.3) for `two_seg_idx` sparse prefill: transposes `Q[16, DK]` once per token, L1D-blocks `Q @ K^T` (`d0+=64`), runs zero-horizontal-op 16-head online softmax across 64-key batches, and lookahead-prefetches `kbuf` in `P @ V` (`1.35×–1.36×` on 15 cores, `max_abs <= 3.35e-8`). Decode `two_seg` remains on `fa_gqa_f16_block`. |
| `GGML_CPU_DSV41_INDEXER_TP` | `1` | Shards DeepSeek-V4.1's 32 `LIGHTNING_INDEXER` heads across all NUMA sockets (`8/socket` on 4-socket hosts, Hyper v15.0), cutting 32K decode indexer latency `4.07×` and 32K chunked prefill `2.47×`. |
| `GGML_CPU_DSV41_CAND_PREMASK` | `1` | Builds FP16 `cand_kq_mask` once at layer 24 for DeepSeek-V4.1 layers `24..36` before `LIGHTNING_INDEXER` (Hyper v15.0), allowing masked 32-key tiles to skip in one AVX-512 instruction. |
| `GGML_CPU_DSV41_FAST_GATHER` | `1` | Zero-cast F16 sparse decode gather + direct I32 sort (`comp_top_k_sorted`, `comp_k_sel`, `dsv41_gather_concat_mask_f16_cb`, Hyper v15.1), replacing 64 `CAST+ARGSORT+GET_ROWS+CONCAT` ops with 24 direct F16 ops (`-40` barriers/step, `2.85×` faster live at 76K). |
| `GGML_CPU_POOL1D_FAST` / `GGML_CPU_TOPK_FAST` | `1` / `1` (default on) | Hyper v15.1 + v15.5 bit-exact (`0.000e+00`) long-context sparse-attention ops: 15-thread AVX-512 `POOL_1D` max-pool stride=8 (`37×–65.8×` on 15 cores at `66K–256K`, `0.757 → 0.019 ms` live at `86K`), group-parallel striped 512-bucket + 8-bit fine radix decode `TOP_K` (`7.9×–10.5×`), and **v15.5** 16-wide AVX-512 512-bucket + `_mm512_mask_compressstoreu_epi32` + 8-bit fine radix prefill `TOP_K` (`3.66×–5.50×` on 15 cores, `3.00×` vs v15.4, `0` bit diffs). |
| `GGML_CPU_MM_PERM_CONT_FUSION` / `GGML_CPU_X16_PREFILL_CHUNK_OPT` | `1` / `1` (default on) | Hyper v15.5 bit-exact (`0.000e+00`) dense prefill & fusion upgrades: fuses `{MUL_MAT, PERMUTE(0,2,1,3), CONT}` via overlap-guarded strided `x16` output (eliminates `39–40` `attn_output_a` `CONT` copies and barriers/step, `1.20×` combined), and adapts prefill `x16` row chunks (`64/128/256`, `<= 384 KiB` L2 weight tile with `(nr0 / pow_c) * ne02 >= nth`; `1.05×–1.09×` on `attn_q_b`, `attn_output_b`, `ffn_down_shexp`). |
| `GGML_CPU_ROPE_FAST` / `GGML_CPU_HC_POST_FAST` | `1` / `1` (default on) | Hyper v15.1 bit-exact (`0.000e+00`) AVX-512 `ROPE`/`ROPE_BACK` (`8×` fewer `cosf`/`sinf` calls, `4.2×–7.1×` on 15 cores) and single-pass `DSV4_HC_POST`/`PRE` (64B-aligned `n_embd` split on decode; token-parallel contiguous streaming + non-temporal `_mm512_stream_ps` on prefill `>= 8 MiB`). |
| `GGML_CPU_HC_RMS_FUSED` / `GGML_CPU_LORA_FUSED` | `1` / `1` (default on) | Hyper v15.1 1-ULP FP32 fusions: unifies `RMS_NORM([20480, nt]) + MUL_MAT(W_T[K,32] hc_f16)` across both decode (`2.19×` at `nt=1`) and prefill (`10×` less DRAM traffic, `1.46×` over transposed unfused), and fuses `[MUL_MAT(a), MUL_MAT(b), SCALE, ADD]` low-rank LoRA (`r=1..16, nt<=16`, `4.2×–5.1×` on 15 cores, `-240` barriers/step on rank-2 80-site LoRA). |
| `GGML_CPU_FA_GQA_SPARSE` | `1` | Zero-allocation AVX-512BW sparse DSA column compaction ($O(n_{\text{vis}})$ instead of $O(n_{\text{kv}})$, up to 4.7× faster at 21K context). |
| `LLAMA_DSV41_SPARSE` | `1` | Enables sparse-attention fast path on DeepSeek-V4.1. |
| `GGML_CPU_HC_MIXES_FUSED` | `1` | Fuses DeepSeek-V4 hyper-connection mixing micro-ops (−640 barriers/step). |
| `GGML_CPU_FUSED_MOE_DOWN` | `1` (default on) | Fuses `MUL_MAT_ID(ffn_down_exps) + CUSTOM(moe_weighted_sum / ffn_moe_out)` inside `tensor_traits_x16` (Hyper v15.4): eliminates the `120 MiB/layer` intermediate tensor write+read (`9.6–14.4 GiB` DRAM traffic per 1,024-tok prefill ubatch) and `40` threadpool barriers/step via disjoint 16-row-aligned slices, once-per-expert parallel `MXFP4` `ypk` packing (`GGML_CPU_FUSED_MOE_DOWN_PREPK=1`), L2-resident (`<= 768 KiB`) accumulators with NT `_mm512_stream_ps` write-out (`GGML_CPU_FUSED_MOE_DOWN_NT=1`), and in-register AVX-512 weighted FMA epilogues (`1.16×–1.23×` bit-exact on 5-tok verify, `1.20×–1.22×` on 1,024-tok prefill, `max_abs <= 2.38e-7`). Safely skips 3D MoE LoRAs via `ggml_can_fuse_subgraph` consumer checks while fusing 2D LoRAs cleanly. |
| `SLOT_SAVE_PATH` (`--slot-save-path`) | Optional NVMe dir | Enables `llama-server` persistent KV/hybrid-state snapshots (`POST /slots/0?action=save|restore|erase`) so long-context (50K–256K) agent workspaces survive restarts and restore in seconds. |

---

## 5. Multi-Beam Markov-Tree DSpark, Pooling & Live Profiling

| Variable | Recommended value | Effect |
| --- | --- | --- |
| `GGML_DSPARK_TREE` | `1` | Enables multi-beam Markov-tree speculation with zero-copy tree-KDA/GDN replay, tree-Engram hashing, and in-place `seq_rm_tree` rollback. |
| `GGML_DSPARK_BEAMS` | `4` | Number of parallel beams tracked during tree expansion (4-beam evaluates `p_min` over `sum_root_cond_p` across distinct root children). |
| `GGML_DSPARK_TREE_SIZE` | `12`–`16` | Maximum draft tree node allocation (`16` for DeepSeek-V4.1, `12` for Kimi). |
| `GGML_DSPARK_COST_ALPHA` / `GGML_DSPARK_COST_ALPHA_HI` | `0.20` / `0.22` (DSV4.1) or `0.01` / `0.02` (Kimi) | Piecewise Dinkelbach optimal-stopping cost coefficients for DSpark tree depth (`best_k=0` skips drafting cleanly when `cum_p < alpha`). On DeepSeek-V4.1 MoE (`T(4)/T(1) ≈ 1.75×`), matching true physical marginal cost (`0.20/0.22` vs legacy `0.05/0.08`) prevented low-confidence over-drafting and lifted live `89K`-context `temp=1.0` decode from `19.9 → 35.40 tok/s` (`74.6%` exact draft acceptance) with `tree_margin=1.0`. |
| `GGML_DSPARK_CTL` | `/tmp/sr950_hyper_<model>_dspark_ctl` | Hot-reloaded 8-field text file (`alpha_lo max_lo p_split max_hi alpha_hi tree_margin ngram_ext p_min`). Keep `tree_margin = 1.0` for strictly exact verification! |
| `GGML_MOE_BATCH_POOL_CTL` | Unset (exact default) | Opt-in control file for confidence-weighted collaborative MoE batch expert pooling on speculative verify trees (e.g. Kimi `12 16 4 0.78 0 0 0.00 16 0.00 0 16` preserves all 16 experts on DSA + first/last 4 layers while pooling 12 on middle KDA layers). Off by default. |
| `GGML_CPU_OP_PROFILE_CTL` / `GGML_CPU_OP_PROFILE_OUT` | Unset (off) | Live per-op profiler trigger and output file path for inspecting `MUL_MAT`, `MUL_MAT_ID`, `meta_fused_reduce`, `FLASH_ATTN_EXT`, and `LIGHTNING_INDEXER` breakdown on a running server. |
