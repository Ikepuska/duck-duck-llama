# Reproducible llama.cpp patch bundles

For the current source map, start with the [reproduction guide](../docs/reproducing.md) and [September 12 complete engine bundles](../engineering/2026-09-12/source-bundles.json). The material below documents earlier source lines and their integration history.

The [September 8 engineering snapshot](../engineering/2026-09-08/README.md) adds eight complete source snapshots and two selected source overlays. Use its pinned-base table for current GLM Full/Flash and Qwen work. The patches below remain historical artifacts; in particular, the old Qwen tensor-split exclusion describes an earlier correctness failure that the later goal engine repairs. Do not stack that exclusion onto the current Qwen source bundle.

Two additional Full snapshots are preserved here: `llama.cpp-a302733-glm-sr950-20260901-session-start.patch` and `llama.cpp-a302733-glm-sr950-20260902-fast-stack.patch`. Both are independent deltas against `a30273376ef669023334fc20ad02ae4ed8196a65`, not patches to stack together. The current Full delta is in the September 8 bundle.

These patches publish the exact source deltas used for the measured CPU and
NUMA work in this repository. Each bundle is pinned to one upstream commit so
it can be audited, reproduced, and rebased deliberately.

| Patch | Pinned llama.cpp base | Scope |
| --- | --- | --- |
| [`llama.cpp-b13005-sr950-hyper-v15.5.patch`](llama.cpp-b13005-sr950-hyper-v15.5.patch) | `0a069810e605f3d5486bfea489164dba46647614` (`b13005`) | **Latest:** SR950 Hyper v15.5 unified engine patch (57 files, `+25,909/-1,543`, 100% bit-exact, verified across 10 silicon cases in [`tools/test_hyper_v155_kernels.cpp`](../tools/test_hyper_v155_kernels.cpp) + full 7-suite regression): everything in v15.4 plus **v15.5** AVX-512 512-bucket histogram + `_mm512_mask_compressstoreu_epi32` + 8-bit fine radix prefill `TOP_K` (`3.66×–5.50×` on 15 cores, `3.00×` vs v15.4, `0` bit diffs), overlap-guarded fused `{MUL_MAT, PERMUTE(0,2,1,3), CONT}` (`GGML_CPU_MM_PERM_CONT_FUSION=1`, cutting `CONT` calls `65 → 26` and saving `39–40` barriers/step across `attn_output_a`), and adaptive L2-optimal dense prefill row chunking (`64/128/256`, `<= 384 KiB` weight tile with `(nr0 / pow_c) * ne02 >= nth`, `GGML_CPU_X16_PREFILL_CHUNK_OPT=1`; `1.20×` `attn_output_a`, `1.05×–1.09×` `attn_q_b`/`attn_output_b`/`ffn_down_shexp`, `0` bit diffs). Live 748B DeepSeek-V4.1-Flash-1214: **`215.99 tok/s`** cold `0 → 79.6K` (`80K`) prefill (`368.5 s`, `+25.6%` vs v15.1 `76.6K`, `needle_ok=True`), **`227.0 tok/s`** `1,024`-tok ubatch compute rate even at **`87.5K` ctx** (`4,511 ms`, `fused_skips: 494 → 572`, `TOP_K` `122.7 → 99.3 ms` despite `+66` more calls), **`33.34 tok/s`** decode @ `79.6K` (`32.60 tok/s` @ `81K`), and `81K` NVMe KV snapshot save/restore in `342 ms / 1.15 s`. |
| [`llama.cpp-b13005-sr950-hyper-v15.4.patch`](llama.cpp-b13005-sr950-hyper-v15.4.patch) | `0a069810e605f3d5486bfea489164dba46647614` (`b13005`) | SR950 Hyper v15.4 unified engine patch (57 files, `+25,755/-1,549`, 100% lossless, verified across 7 silicon cases in [`tools/test_hyper_v154_moe_down.cpp`](../tools/test_hyper_v154_moe_down.cpp)): everything in v15.3 plus **v15.4** fused `MUL_MAT_ID(ffn_down_exps) + CUSTOM(moe_weighted_sum / ffn_moe_out)` (`GGML_CPU_FUSED_MOE_DOWN=1`) with parallel once-per-expert `MXFP4` `ypk` packing (`10×` fewer packs), L2-resident (`<= 768 KiB`) accumulators + non-temporal `_mm512_stream_ps` write-out, and in-register AVX-512 weighted FMA epilogues (`ggml_gemm_{prepk,ptrs}_mxfp4_x16_q8_0_wadd`) — eliminating `120 MiB/layer` intermediate write+read (`14.4 GiB`/ubatch) and `40` barriers/step (`1.20×–1.22×` on 15-core 1,024-tok prefill, `1.16×–1.23×` bit-exact on 5-tok verify). Live 748B DeepSeek-V4.1-Flash-1214: **`43.76 tok/s`** cold stock / **`61.27 tok/s`** cold abliterated LoRA C++20 codegen, **`227.82 tok/s`** cold `0 → 51.5K` prefill (**`235.14 tok/s`** at 32.8K, `F+1:ffn_down_exps` `497.9 → 429.9 ms` = `-68.0 ms`/ubatch vs v15.3), **`38.84 tok/s`** decode at `53.7K` ctx, plus verified `--slot-save-path` NVMe KV snapshots (`53,725` tok saved in `217 ms`, restored in `994 ms`, `99.9%` prefill skip). |
| [`llama.cpp-b13005-sr950-hyper-v15.3.patch`](llama.cpp-b13005-sr950-hyper-v15.3.patch) | `0a069810e605f3d5486bfea489164dba46647614` (`b13005`) | SR950 Hyper v15.3 unified engine patch (57 files, `+25,022/-1,549`, 100% lossless, verified across 13 silicon cases in [`tools/test_hyper_v153_kernels.cpp`](../tools/test_hyper_v153_kernels.cpp)): everything in v15.1 plus **v15.2** K-outer L2-tiled `LIGHTNING_INDEXER` prefill (`TB_OUTER` up to `128` + reverse causal scan, `32×` fewer `K_idx` re-reads/transposes, `1.33×–1.81×` faster at 128K, `max_err <= 1.90e-6`) and **v15.3** 16-head AVX-512 `two_seg_idx` sparse prefill FlashAttention (`T=64`, L1D `d0+=64` blocking, `P@V` lookahead prefetch, `1.35×–1.36×` on 15 cores, `max_abs <= 3.35e-8`, intentionally keeping decode `two_seg` on the faster `fa_gqa_f16_block` path), flat contiguous 3D + 4×-unrolled AVX-512 + K-split `RMS_NORM` (`1.92×` on 3D `q_norm`, `0.00e+00` error), and contiguous non-temporal `_mm512_stream_ps` `moe_weighted_sum_op` (`1.74×` live at 44K: `112.8 → 64.7 ms`). Live 748B DeepSeek-V4.1-Flash-1214 prefill: **`238.9 tok/s`** cold 5.4K, **`231.9 tok/s`** at 42.2K context (`-2.9%` drop across 38K tokens; `4,497 → 4,418 ms` live 44K ubatch, `100%` needle accuracy). |
| [`llama.cpp-b13005-sr950-hyper-v15.1.patch`](llama.cpp-b13005-sr950-hyper-v15.1.patch) | `0a069810e605f3d5486bfea489164dba46647614` (`b13005`) | SR950 Hyper v15.1 unified engine patch (57 files, 100% lossless, verified across 25 silicon cases in [`tools/test_hyper_v151_kernels.cpp`](../tools/test_hyper_v151_kernels.cpp)): everything in v15.0 plus `65.8×` 15-thread AVX-512 `POOL_1D`, `7.9×–10.5×` group-parallel striped radix exact `TOP_K`, `4.2×–5.1×` fused 15-thread low-rank LoRA (`-240` barriers/step), `4.2×–7.1×` exact AVX-512 `ROPE`/`ROPE_BACK`, unified fused `RMS_NORM` + transposed 64B-aligned `W_T[K,32]` `hc_f16` (decode + `1024`-tok prefill, `10×` less DRAM traffic), 16-row-interleaved exact BF16 router (`2.1×` prefill SGEMM + balanced K-split decode), zero-cast F16 sparse decode gather (`-40` barriers/step), token-parallel non-temporal `DSV4_HC_POST`/`PRE`, split-gate/up & 2D prefill `x16` load balancing, `65,536`-token DSpark suffix n-gram window + Dinkelbach `best_k=0` (`0.20/0.22` physical MoE `cost_alpha`), enabling native **`256K` (`262,144`)** lossless `f16` KV context (`0.80 GiB` total) and **`35.40 tok/s`** sustained (`8,026` tok, `74.6%` exact draft acceptance, `61.9 tok/s` bursts) at **`88.9K` context** with rank-2 LoRA active. |
| [`llama.cpp-b13005-sr950-hyper-v15.0.patch`](llama.cpp-b13005-sr950-hyper-v15.0.patch) | `0a069810e605f3d5486bfea489164dba46647614` (`b13005`) | SR950 Hyper v15.0 unified engine patch (57 files): everything in v14.9 plus zero-copy indexed two-segment sparse prefill `FA_GQA` (`ggml_flash_attn_ext_two_seg_idx`, `4.35×–4.64×` on 15 cores at `16K–32K`, `O(1)` scaling, `max_diff=2.24e-8`) and 4-socket head-sharded `LIGHTNING_INDEXER` (`32→8` heads/socket) + cached FP16 candidate-block pre-mask (`4.07×` 32K decode, `2.47×` 32K chunked prefill, `0` mask mismatches); matched live `53,157`-token DeepSeek-V4.1-Flash-1214 A/B: cold prefill `130.1 → 188.5 tok/s` (`+44.9%`, `-126.6 s`, peak `203.93 tok/s`, `197.19 tok/s` to 32K, `5.82×` flatter slope) and `53K`-context decode `24.85 → 30.34 tok/s` (`+22.1%`). Tests: [`tools/test_hyper_v150_sparse_prefill.cpp`](../tools/test_hyper_v150_sparse_prefill.cpp), [`tools/test_hyper_v150_meta_indexer.cpp`](../tools/test_hyper_v150_meta_indexer.cpp) |
| [`llama.cpp-b13005-sr950-hyper-v14.9.patch`](llama.cpp-b13005-sr950-hyper-v14.9.patch) | `0a069810e605f3d5486bfea489164dba46647614` (`b13005`) | SR950 Hyper v14.9 unified engine patch (57 files): everything in v14.8 plus 16-column `MXFP4_x16`/`Q8_0_x16` (`NR=1..16`, `522,240/522,240` nonzero bit-exact, `+16.8–21.1%` DRAM-streaming at `N_tok=14..16`, `+33.6%` peak `NR=12→16`, `+7.3–8.2%` L3-hot) and 3D MoE `MUL_MAT_ID` + 4-branch `moe_weighted_sum` Zero-AllReduce META TP LoRA fusion (`1` boundary across 4 partial branches, `max_diff=1.43e-6`); live records: DeepSeek-V4.1 `46.33 tok/s` cold coding / `33.80 tok/s` at 5.4K with 122-site 3D-MoE LoRA, Qwen4 `39.86 tok/s`. Tests: [`tools/test_hyper_v149_x16.cpp`](../tools/test_hyper_v149_x16.cpp), [`tools/test_hyper_v149_meta_lora.cpp`](../tools/test_hyper_v149_meta_lora.cpp) |
| [`llama.cpp-b13005-sr950-hyper-v14.8.patch`](llama.cpp-b13005-sr950-hyper-v14.8.patch) | `0a069810e605f3d5486bfea489164dba46647614` (`b13005`) | SR950 Hyper v14.8 unified engine patch (57 files): everything in v14.7 plus 16-column `NF4-prepk` unlock (`+15.1–25.7%` 15-core, up to `6,346 GOPS`) and adaptive balanced MoE `MUL_MAT_ID_ACT` tiling up to `288` rows (`+9.7–23.7%` 15-core `DSV4.1` `MXFP4`, `+5.0–8.0%` live matched full-model speedups: DeepSeek-V4.1 `188.52 tok/s` cold 4K prefill / `43.43 tok/s` cold Rust / `74.01 tok/s` warm; Qwen4 `231.97 tok/s` pp / `32.45 tok/s` code). [Case study](../docs/case-studies/sr950-hyper-v14.md) |
| [`llama.cpp-b13005-sr950-hyper-v14.7.patch`](llama.cpp-b13005-sr950-hyper-v14.7.patch) | `0a069810e605f3d5486bfea489164dba46647614` (`b13005`) | SR950 Hyper v14.7 unified engine patch (57 files): everything in v14.6 plus shared-`ypk` fused dual `gate+up` GEMM across all 7 `x16` formats (`+8.4–21.5%` 15-core `MXFP4` decode/verify, `+8.9%` / `4,255 GOPS` prefill, `+16.7–19.8%` Kimi `Q2_K`/`Q3_K`), Kimi `Q2_K`/`Q3_K` `nb <= 32` (`K=7168`) L1-prepack fix, and zero-false-sharing once-per-op `Q8_0`/`MXFP4` dense activation prepacking (`+14.6–48.4%` single-core `Q8_0`, `+5.2%` Qwen4 cold 4.2K prefill to `231.95 tok/s`, `+6.1%` coding decode to `31.79 tok/s`). [Case study](../docs/case-studies/sr950-hyper-v14.md) |
| [`llama.cpp-b13005-sr950-hyper-v14.6.patch`](llama.cpp-b13005-sr950-hyper-v14.6.patch) | `0a069810e605f3d5486bfea489164dba46647614` (`b13005`) | SR950 Hyper v14.6 unified engine patch (57 files): everything in v14.5 plus zero-inner-loop-spill `Q4_K`/`Q5_K`/`Q6_K` AVX-512 VNNI kernels (`NR=1..12`, zero-`vpmulld` `Q4_K`, up to +98.3% on 15 cores), dense `Q8K_PREPK`, 3D `MUL_MAT` `NF4-prepk`, `MOE_TILE_BATCH` 256-row clamp (+50.2% `MXFP4` gate+up prefill), and `MXFP4`/`Q8_0` decode pack-threshold tuning (+6–18.8%). [Case study](../docs/case-studies/sr950-hyper-v14.md) |
| [`llama.cpp-b13005-sr950-hyper-v14.5.patch`](llama.cpp-b13005-sr950-hyper-v14.5.patch) | `0a069810e605f3d5486bfea489164dba46647614` (`b13005`) | SR950 Hyper v14.5 unified engine patch (57 files): 4-socket NUMA TP + 64-aligned FFN balance, zero-AllReduce META TP LoRA & 16× smaller `ffn_moe_out` PARTIAL AllReduce, zero-spill L1-prepacked AVX-512 VNNI kernels (`NF4`/`Q2_K`/`Q3_K`/`MXFP4`/`Q8_0` `NR=1..12`), 10× transposed AVX-512 `LIGHTNING_INDEXER`, 4.7× sparse DSA `FA_GQA` compaction + zero-copy two-seg `FA_GQA`, fused Kimi/DSV4/MoE ops, 4-beam Markov-tree DSpark (`seq_rm_tree`, `fc.weight` `BF16→NF4-prepk`), and confidence-weighted MoE-Spec batch pooling. [Case study](../docs/case-studies/sr950-hyper-v14.md) |
| [`llama.cpp-b249-cpu-numa.patch`](llama.cpp-b249-cpu-numa.patch) | `3173a56471c1753650cd806694145ffd6dcace67` (build 249) | Linux per-socket CPU devices, asynchronous execution, Meta fixes, direct F32 collective |
| [`llama.cpp-b249-qwen4exp-mtp.patch`](llama.cpp-b249-qwen4exp-mtp.patch) | `3173a56471c1753650cd806694145ffd6dcace67` (build 249) | Qwen3.8/Qwen4 experimental conversion, architecture, and detached MTP-sidecar support |
| [`llama.cpp-a302733-glm-sr950.patch`](llama.cpp-a302733-glm-sr950.patch) | `a30273376ef669023334fc20ad02ae4ed8196a65` | Integrated CPU-NUMA, GLM tensor-parallel/speculative support, compact-quant and x86 kernel work, tests |
| [`numa-reduce-nontemporal-stores.patch`](numa-reduce-nontemporal-stores.patch) | q4e goal engine (2026-09-04 line) | Non-temporal stores for the three remote copies written by the cross-socket all-reduce. Bit-identical; +5-10% decode and +11-13% prefill on Qwen3.8-Flash-Next, +2-3% on GLM-5.3-Flash |
| [`kv-seq-rm-bounded-scan.patch`](kv-seq-rm-bounded-scan.patch) | q4e goal engine (2026-09-04 line) | `llama_kv_cache::seq_rm` scans the used prefix instead of all cells; the full scan ran once per slot per speculative rollback at 256K context |
| [GLM-5.3-Flash decode series, 09-18 to 09-20](README-20260920-glm5next.md) | glm5n goal engine (2026-09-04 line) over the published 09-11 CPU sources | Seventeen changes in sixteen patch files, all in production (revision h, 2026-09-20): pooled-indexer fusion that survives an output placed over its inputs, a blocked lightning-indexer score kernel with radix top-k, fused/wider pooled-indexer kernels, flat state copy, pooled-result cache, batch-invariant cell-split MQA attention, selection top-k with tie fallback, gated delta net by state row, one worker team per NUMA device, thread-free graph-input uploads in the tensor-parallel backend, a software prefetch in the Q5_K expert kernel, bounded KV rollback, cache-only MTP catch-up, MTP query rows, MTP draft loop (merge, direct pick, constant-shape batches), coupled draft/verifier sampling, sampler host cost. All but the attention kernel are output-identical; the attention kernel moves output toward float64 because the stock kernel sums V in FP16 |
| [MiMo-V2.6-Pro engine layers and feature patches](../engineering/2026-09-23/README.md#rebuilding-the-mimo-engine) | unslothai/llama.cpp `2e0e57f1` + the 09-12 glm5n-goal-0904 patch | Two ordered layers that rebuild the production MiMo runtime (`build-prod-0922j`), verified identical to it across 2,741 engine files, plus one patch per change: the DFlash drafter fixes, grouped-query split-KV flash attention, multi-column and paired-group x16 GEMM, the exact MoE weighted sum, the XML tool-call parser, image-token limits for the MiMo vision projector. Kernel changes are bit-identical except the attention kernel, which removes FP16 accumulation error |
| [`upstream-pr-meta-tp-zero-allreduce-lora.patch`](upstream-pr-meta-tp-zero-allreduce-lora.patch) | `0a069810e605f3d5486bfea489164dba46647614` (`b13005`) | Candidate only (3 files), not submitted. Standalone Zero-AllReduce META tensor-parallel LoRA support (`--split-mode tensor` + `--lora`) for multi-GPU & multi-socket CPU covering both 2D `MUL_MAT` and 3D MoE `MUL_MAT_ID` + 4-branch `get_i_delayed_branch` chaining and graph-ending delayed-reduce safety fix; verified with [`tools/test_meta_tp_lora.cpp`](../tools/test_meta_tp_lora.cpp) (`max_diff <= 2.38e-7`) and [`tools/test_hyper_v149_meta_lora.cpp`](../tools/test_hyper_v149_meta_lora.cpp) (`1` AllReduce across 4 branches, `max_diff=1.43e-6`). See [upstream candidates](../docs/upstream-candidates.md) |
| [`upstream-cpu-fattn-f32-accumulate.patch`](upstream-cpu-fattn-f32-accumulate.patch) | ggml-org/llama.cpp `b23efaa2ef147f547ee75cbf0c621d61904de80e` | Candidate only, not submitted. CPU flash attention sums V in FP16 with an F16 cache; F32 accumulation cuts the error 75x for +17-21% in the op. See [upstream candidates](../docs/upstream-candidates.md) |
| [`topk-linear-selection.patch`](topk-linear-selection.patch) | q4e goal engine (2026-09-04 line) | **REFUTED IN PRACTICE 2026-09-15, do not promote.** `GGML_Q4E_TOPK=2` makes the selection ~4-7% cheaper per cycle but drops draft acceptance from 89% to 64%, for 7-17% WORSE net throughput. Masked (-INFINITY) scores make the tie tail arbitrary, so the selected key set differs from `std::partial_sort` and the model attends elsewhere. The microbenchmark missed it by feeding pure normals. Retained as a record of the measurement. |
| [`qwen4exp-ssm-mirror-type-independent.patch`](qwen4exp-ssm-mirror-type-independent.patch) | q4e goal engine (2026-09-04 line) | **DISPROVEN 2026-09-14, do not enable.** `GGML_Q4E_SSM_MIRROR=1` was intended to make the tensor-split rule independent of quantisation type, but it breaks a working model: the control arm running the unmodified Q6_K_XL production model with the knob on also failed to load. `handle_gated_delta_net` accepts only all-MIRRORED or all-SPLIT_AXIS_1, so mirroring two projections creates an invalid mix. Retained as a record of the attempt and its refutation |

The two build-249 patches may be applied together. The GLM integration is a
separate source line and must not be stacked on them. Verify downloads against
[`SHA256SUMS`](SHA256SUMS), and see [`ATTRIBUTION.md`](ATTRIBUTION.md) for
provenance.

**Required to run GLM-5.3-Flash — apply this one.**
[`glm5next-x16-moe-expert-bound.patch`](glm5next-x16-moe-expert-bound.patch) raises the x16 mixed-expert active list from 256 to
512 entries. GLM-5.3-Flash has 288 routed experts, so the published engine aborts on
`GGML_ASSERT(n_as <= 256)` inside `tensor_traits_x16::forward_mul_mat_id` the moment the first token is decoded — after the
model has loaded, which makes it read like a model problem. The measured host always ran 512 in a private repack object, so the
recorded results are unaffected and the published engine was simply never exercised at this expert count. Reported by an
outside tester on 2026-09-21.

**Safety fix — apply this one.**
[`qwen4exp-exclude-from-tensor-split.patch`](qwen4exp-exclude-from-tensor-split.patch)
adds `LLM_ARCH_QWEN4EXP` to `llm_arch_supports_sm_tensor()`'s exclusion list.
Without it, `--split-mode tensor` on Qwen3.8-Flash-Next produces **silently wrong
output** — fluent nonsense, no error — while running ~45% faster than the correct
path, so throughput tuning selects for it. With it, that configuration fails at
load with a clear message and the single-node path is unaffected. Verified both
ways. Evidence:
[`benchmarks/qwen4exp-tensor-split-corruption.md`](../benchmarks/qwen4exp-tensor-split-corruption.md).

**Porting the CPU-NUMA backend to a model-support branch that lacks it** —
including how to tell "not compiled in" from "not in the tree", and the
`--list-devices` check that misleads if you forget the environment variable —
is documented separately in [`PORTING.md`](PORTING.md). The build-249 CPU-NUMA
patch has been verified to apply cleanly onto the `glm5next` support line
(base `2e0e57f1`), which is a different lineage from its own base.

## SR950 Hyper v15.5 (`llama.cpp-b13005-sr950-hyper-v15.5.patch`)

`llama.cpp-b13005-sr950-hyper-v15.5.patch` (superseding `v15.4` through `v14.5`, all retained alongside it for reproducibility) is a single self-contained delta against upstream
`ggml-org/llama.cpp` tag `b13005` (`0a069810e605f3d5486bfea489164dba46647614`). It requires no earlier
patch layers and applies cleanly with `git apply --check`.

Apply and build on an AVX-512 VNNI Linux host (Cascade Lake-SP or newer):

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 0a069810e605f3d5486bfea489164dba46647614
git apply --check /path/to/llama.cpp-b13005-sr950-hyper-v15.5.patch
git apply /path/to/llama.cpp-b13005-sr950-hyper-v15.5.patch

cmake -S . -B build-hyper \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_OPENMP=OFF \
  -DGGML_AVX512_VNNI=ON \
  -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_SERVER=ON
cmake --build build-hyper -j --target llama-server
```

Note `-DGGML_OPENMP=OFF`: the per-socket `CPU-NUMA` backend manages its own pinned worker pools and
shared executors, so OpenMP should stay off to avoid thread oversubscription. Use the parameterized
launchers in [`profiles/`](../profiles/README.md):

- [`profiles/launch-deepseek-v41-flash-1214.sh`](../profiles/launch-deepseek-v41-flash-1214.sh) (default `256K` native lossless `f16` KV + exact `0.20/0.22` DSpark)
- [`profiles/launch-kimi-k31-pro.sh`](../profiles/launch-kimi-k31-pro.sh)
- [`profiles/launch-qwen4-35b-a3b.sh`](../profiles/launch-qwen4-35b-a3b.sh)

Unit verification for Hyper v15.5 (prefill `TOP_K`, fused `attn_output_a`, dense prefill chunking), Hyper v15.4 (fused MoE-down), Hyper v15.2–v15.3 (`LIGHTNING_INDEXER`, `two_seg_idx` H16, `RMS_NORM`), and all 25 Hyper v15.1 kernel & fusion paths is published in
[`tools/test_hyper_v155_kernels.cpp`](../tools/test_hyper_v155_kernels.cpp),
[`tools/test_hyper_v154_moe_down.cpp`](../tools/test_hyper_v154_moe_down.cpp),
[`tools/test_hyper_v153_kernels.cpp`](../tools/test_hyper_v153_kernels.cpp), and
[`tools/test_hyper_v151_kernels.cpp`](../tools/test_hyper_v151_kernels.cpp), alongside the v15.0 sparse prefill & 4-socket indexer tests ([`tools/test_hyper_v150_sparse_prefill.cpp`](../tools/test_hyper_v150_sparse_prefill.cpp), [`tools/test_hyper_v150_meta_indexer.cpp`](../tools/test_hyper_v150_meta_indexer.cpp)) and `x16` bit-exactness suites ([`tools/test_hyper_v149_x16.cpp`](../tools/test_hyper_v149_x16.cpp), [`tools/test_hyper_v145_x16.cpp`](../tools/test_hyper_v145_x16.cpp)). See the
[SR950 Hyper v14 case study](../docs/case-studies/sr950-hyper-v14.md) and [DeepSeek-V4.1-Flash-1214 guide](../docs/models/deepseek-v41-flash-1214.md) for architecture details,
environment knobs, measured throughput, and validation boundaries.

## Build-249 CPU-NUMA backend

`llama.cpp-b249-cpu-numa.patch` adds an opt-in Linux CPU device for each NUMA
node. It:

- discovers one hardware thread per physical core while respecting affinity;
- exposes `CPU-NUMA0`, `CPU-NUMA1`, and so on as llama.cpp devices;
- allocates device buffers with strict `mbind()` placement;
- gives each device a persistent, pinned worker pool and asynchronous
  dispatcher;
- fixes Meta host-view mapping and graph-metadata lifetime issues;
- provides a narrow direct host-memory F32 all-reduce, with the corrected
  generic Meta collective as fallback;
- enables device selection in server, common tools, and benchmark binaries.

The feature is Linux-only and disabled unless `GGML_CPU_NUMA_DEVICES=1`.
Runtime documentation is added as `docs/backend/CPU-NUMA.md` in the patched
tree.

Apply and build:

```bash
git checkout 3173a56471c1753650cd806694145ffd6dcace67
git apply --check /path/to/llama.cpp-b249-cpu-numa.patch
git apply /path/to/llama.cpp-b249-cpu-numa.patch

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON \
  -DGGML_OPENMP=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=ON
cmake --build build -j
```

The measured four-node runtime contract is:

```bash
export GGML_CPU_NUMA_DEVICES=1
export GGML_CPU_NUMA_THREADS=12
export GGML_CPU_NUMA_POLL=100
export GGML_CPU_NUMA_DIRECT_ALLREDUCE=1
```

Select `CPU-NUMA0` through `CPU-NUMA3`, use tensor split `1,1,1,1`, and treat
the thread count as *per node*. The ready-to-edit Qwen profile is
[`profiles/launch-qwen38-27b.sh`](../profiles/launch-qwen38-27b.sh).

## Build-249 Qwen experimental and MTP support

`llama.cpp-b249-qwen4exp-mtp.patch` is deliberately path-scoped to Qwen
conversion, GGUF mappings, architecture/model loading, and Qwen4 experimental
model code. Apply it to a clean base by itself, or after the CPU-NUMA patch:

```bash
git checkout 3173a56471c1753650cd806694145ffd6dcace67
git apply /path/to/llama.cpp-b249-cpu-numa.patch       # optional
git apply --check /path/to/llama.cpp-b249-qwen4exp-mtp.patch
git apply /path/to/llama.cpp-b249-qwen4exp-mtp.patch
```

Build with the same CMake command above. For MTP, pass a detached sidecar:

```bash
llama-server \
  --model "$MODEL" \
  --spec-type draft-mtp \
  --spec-draft-model "$MTP_MODEL" \
  --spec-draft-n-max 3 \
  --spec-draft-n-min 0 \
  --spec-draft-p-min 0.2
```

The source basis and authors are listed in
[`ATTRIBUTION.md`](ATTRIBUTION.md).

## GLM/SR950 integration

`llama.cpp-a302733-glm-sr950.patch` is the complete tracked delta from the
pinned base. It contains:

- CPU-NUMA devices, Meta correctness fixes, sharded execution, and collectives;
- GLM model, conversion, tensor-parallel, MTP, and server integration;
- exact compact IQ2/IQ3 kernels and expanded Q5_K/Q8_0 x86 paths;
- repack, multi-row speculative-verification, and MoE kernel work;
- focused backend, argument-parser, model-resolution, and server tests.

Apply it only to its own base:

```bash
git checkout a30273376ef669023334fc20ad02ae4ed8196a65
git apply --check /path/to/llama.cpp-a302733-glm-sr950.patch
git apply /path/to/llama.cpp-a302733-glm-sr950.patch

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON \
  -DGGML_OPENMP=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=ON
cmake --build build -j
```

Use [`profiles/launch-glm53-full.sh`](../profiles/launch-glm53-full.sh) as the
four-node starting point. The benchmark-selected general profile uses MTP
depth 2 with no confidence gate. The deeper request-scoped profile is intended
only for agentic replay traffic.

## Validation and limits

- All three files pass `git apply --check` against their exact pinned bases.
- Both build-249 patches also apply sequentially to the same clean checkout.
- The build-249 combined source built in Release mode. Of 62 CTest entries, 61
  passed; the remaining tokenizer case could not run because six test fixtures
  were checked out as 132-byte Git LFS pointer files.
- The GLM source delta is whitespace-clean and applies cleanly. Its benchmarked
  executable exercised the production model, MTP, server endpoints, and focused
  kernel paths.
- Strict `mbind()` may fail in containers, restricted services, or when a node
  lacks local memory. It fails explicitly instead of silently losing locality.
- The direct collective accepts only compatible contiguous F32 tensors owned
  by matching CPU-NUMA devices. All other cases use the generic path.
- Every rebase needs a clean build, backend tests, deterministic output
  comparison, and a full-service A/B. Microbench wins have regressed the
  complete service before.

These patches are experimental research artifacts, not upstream-supported
interfaces.
