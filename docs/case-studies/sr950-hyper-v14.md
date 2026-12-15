# SR950 Hyper v14: scaling sparse frontier MoE models to 15–45+ tok/s on four CPU sockets

**Patch:** [`patches/llama.cpp-b13005-sr950-hyper-v14.6.patch`](../../patches/llama.cpp-b13005-sr950-hyper-v14.6.patch) against upstream `ggml-org/llama.cpp` tag `b13005` (`0a069810e605f3d5486bfea489164dba46647614`, 57 files changed).

This case study documents the December 2026 engineering series (Hyper v1 through v14.6) targeting large sparse mixture-of-experts models with sparse attention and multi-token/Markov drafters on the four-socket Cascade Lake-SP host (4× Xeon Gold 6242, 64 physical cores, 755 GiB DDR4-2400, 360 GB/s STREAM Triad, ~435 GB/s aggregate read-only streaming, zero GPUs).

Across this series:

- **DeepSeek-V4.1-Flash (`748B-A16B`: 551.9B trunk + MoE experts + 196.6B Engram; 16B active)** moved from the September 2026 native short-context prototype (1.800 tok/s) to **34.00 tok/s** mean decode across a 16-task cold reasoning/coding suite on `1017` (15/16 passed, 9,300 generated tokens, exact `tree_margin=1.0`, lossless `MXFP4` experts) and **44.73–44.99 tok/s** cold code/parallel-tool decode (**42.28** w/ zero-AllReduce LoRA, **59.21** warm) / **121.9–179.2 tok/s** prefill (up to 28.5K context) on `1214`.
- **Kimi-K3.1-Pro-General (`1.758T` non-uniformly expert-pruned derivative of Moonshot's `2.8T` checkpoint, `536–896` experts/layer; retaining the full `~104–105B` active parameters/token, ~646 GiB in RAM)** moved from ~9.1 tok/s exact baseline to **15.30–15.93 tok/s** across an 11-task reasoning/coding suite (up to **25.63 tok/s** on code) at matched 10/11 accuracy under selective KDA expert pooling, while cutting `0 → 12K` cumulative prefill time by **1.73×** (`511.9 s → 295.8 s`) and flattening long-context slope by **8.0×** (`+9.10 s → +1.15 s` per `+2K` KV tokens).

Every optimization below is reproducible from the single pinned patch and the parameterized launchers in [`profiles/`](../../profiles/README.md).

## 1. Hardware constraints and design premise

On a four-socket DDR4-2400 host with 755 GiB RAM and no GPUs:

- **Capacity is not the bottleneck; DDR4 byte efficiency and UPI traffic are.** Even a 646 GiB 1.76T checkpoint fits entirely in local NUMA DRAM (`~162 GiB`/socket) with zero SSD paging. Tiering cold weights to NVMe/SSD would replace ~435 GB/s aggregate DRAM streaming with < 3 GB/s disk reads and is counterproductive once the checkpoint fits in RAM.
- **One free physical core per socket (`nth = 15` on 16-core sockets)** prevents OS preemption from stalling all four sockets at cross-socket collectives.
- **Speculative verification shifts the bottleneck from memory bandwidth to AVX-512 compute and register pressure.** At `NR = 1` (single-token decode), DDR4 bandwidth dominates; at `NR = 6..12` (speculative verify trees and prefill tiles), naive per-column unpacking and ZMM register spills collapse throughput well below DRAM bandwidth.

## 2. Four-socket NUMA tensor parallelism and collective elimination

### 64-aligned FFN splitting and UPI reduction ceiling
Misaligned FFN shard boundaries forced unbalanced work across sockets before each barrier. Aligning the 4-socket FFN split to 64-element boundaries (`576 × 4` on DeepSeek-V4.1) cut `meta_fused_reduce` from **8.86 ms → 1.91 ms** per decode step.

For wider models such as Kimi K3.1 Pro (`n_embd = 7168`), an 8–12 token verify batch produces up to `7168 × 12 = 86,016` floats per reduction. Raising `GGML_CPU_NUMA_FUSED_REDUCE_SINGLE_MAX_ELEMENTS` from `65536` to `98304` keeps the reduction on the 4-thread path instead of spilling into 8-thread UPI contention.

### 16× smaller `ffn_moe_out` PARTIAL AllReduce
On standard MoE tensor parallelism, `ffn_down_exps` produces `[n_embd, n_expert_used, n_tokens]` (`K = 16` expert outputs per token on Kimi). Reducing before the weighted sum sends `16×` more bytes across UPI than reducing after it. Because weighted summation is linear across shards, `ggml_meta_is_moe_weighted_sum` delays the PARTIAL AllReduce past `ffn_moe_out` / `mtp_ffn_moe_out` (shape-guarded with `src[2] == nullptr` so 4-source operators with per-expert post-norm are unaffected).

On live Kimi K3.1 Pro profiling (`1024`-token prefill ubatches), `CUSTOM:meta_fused_reduce` dropped **3.20×** (`2,094 ms → 655 ms`, saving **1.44 s/ubatch**), and decode reductions hit the UPI latency floor (**10.68 ms** across 394 calls, `25.5 µs`/call). Adaptive `sched_yield` / `std::this_thread::yield` after 8,192 barrier spins (~400 µs) avoids burning CPU cycles during long kernel tails.

### Zero-AllReduce META TP LoRA linear delay
Applying a low-rank LoRA adapter (`y = W x + B (A x)`) under `--split-mode tensor` previously failed or forced an extra AllReduce after `A` on row-sharded (`AXIS_0`) projections. Using exact linearity:

$$B \cdot \sum_{s=0}^{3} (A_s x_s) = \sum_{s=0}^{3} (B \cdot A_s x_s)$$

the META backend absorbs low-rank (`r <= 64`) `MIRRORED` LoRA `B` projections directly into the `PARTIAL` stream before the existing base-layer AllReduce, fusing chained `PARTIAL + PARTIAL` additions without extra collectives. On Kimi K3.1 Pro with a 222-tensor (111-pair, 6.4 MiB F32) LoRA adapter loaded via `--lora-scaled`, the decode step remains at **394 exact AllReduces** with **< 1 ms** runtime overhead, and supports zero-overhead per-request hot-swap via `--lora-init-without-apply`.

## 3. Zero-spill L1-prepacked AVX-512 VNNI kernels (v14.3 – v14.8)

### Diagnosing the multi-column compute collapse
Decode-step profiling on Kimi K3.1 Pro (`66× Q2_K + 22× Q3_K + 4× MXFP4` gate/up; `32× Q2_K + 56× Q3_K + 4× MXFP4` down) exposed a **4.2× throughput collapse** at speculative batch sizes `NR = 6..12` (`118.8 GB/s` aggregate vs 360 GB/s DRAM). Disassembly showed three culprits:
1. Per-block scalar/Port-0-only `vpmulld` scale multiplies (~320/block);
2. ZMM accumulator spills to the stack once `NR >= 6` exceeded Cascade Lake's 32 ZMM registers (including 167 stack spills at `NR=12` in `Q6_K`, 58 in `Q5_K`, and 31 in `Q4_K`);
3. Scattered `NR`-way `y[j][b].qs` pointer chasing on every K-block.

### L1-prepacked zero-spill kernels (`NR = 1..12`)
Across v14.3 through v14.6, we rewrote the `x16` multi-column kernels for **every** quantization format — `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `NF4`/`NF3`, `MXFP4`, and `Q8_0` (`ggml/src/ggml-cpu/arch/x86/repack.cpp` and `ggml/src/ggml-cpu/repack.cpp`):

- **Once-per-matmul L1 activation prepacking (`GGML_CPU_NF_PREPK=1`, `GGML_CPU_NF_PREPK_3D=1` for 3D batched attention, `GGML_CPU_Q8K_PREPK=1`, `GGML_CPU_Q8K_PREPK_DENSE=1`, and tuned stack auto-prepack for `MXFP4_x16`/`Q8_0_x16`):** packs the `NR` activation vectors into a contiguous L1-resident `[b][group][NR]` layout so the inner loop loads weights and broadcasts activations sequentially with zero pointer chasing.
- **Zero inner-loop ZMM stack spills (verified via `objdump`):** uses 2-group/pair-subblock/4-subblock register schedules for low `NR`, switches to compact anti-CSE 1-subblock/1-group `{1to16}` VNNI (`vpdpbusd`) up to `NR = 12`, eliminates `vpmulld` completely on `Q4_K` (exact 16-elem half-split `vpmaddwd`, `|C| <= 30,720 < 32,767`), `Q2_K`, `Q3_K`, and `NF4`, and replaces min/bias `vpmulld`s with `vpmaddwd` on `Q4_K`/`Q5_K`/`Q6_K`.
- **4 KiB page-crossing `_MM_HINT_T1` prefetch** on `MXFP4`, `NF4`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, and `Q6_K` streams, keeping the hardware prefetcher fed across 4 KiB page boundaries.
- **2× wider prefill tiles, shared-`ypk` dual `gate+up` GEMM, Kimi `nb<=32` fix & once-per-op `Q8_0`/`MXFP4` dense `prepk` (v14.5–v14.7):** raising `gemm_wmax2` to **`12`** cuts prefill DRAM weight loads by **2.0×–2.4×**; clamping `GGML_CPU_X16_MOE_TILE_BATCH=512` to `tile_stack_max (256)` delivered **+50.2%** on 15-core `MXFP4` gate+up prefill (`2,601 → 3,907 GOPS`); v14.7 adds shared-`ypk` dual `gate+up` GEMM across all 7 `x16` formats (`+8.4%` to `+21.5%` on 15-core `MXFP4` decode/verify and **`+8.9%` to `4,255 GOPS`** on 15-core prefill, `+16.7–19.8%` on Kimi `Q2_K`/`Q3_K` `NR=12`), raises Kimi `Q2_K`/`Q3_K` `nb` limit `16 → 32` (`K=7168`), and adds zero-false-sharing once-per-op `Q8_0`/`MXFP4` dense activation prepacking (`+14.6% to +48.4%` single-core `Q8_0`, driving Qwen4-35B cold 4.2K prefill `220.48 → 231.95 tok/s` **`+5.2%`** and coding decode `29.95 → 31.79 tok/s` **`+6.1%`**).

#### Measured kernel gains (all nonzero & bit-exact `max_diff = 0.000e+00` vs single-column GEMV)

| Kernel & measurement scope | Before | After | Gain | Verification |
| --- | ---: | ---: | ---: | --- |
| `Q2_K_x16` (15T NUMA-0, `NR=6 / 8 / 12`, v14.2 → v14.3) | `47.4 / 35.7 / 17.3 GB/s` | `59.0 / 46.3 / 33.3 GB/s` | **+24% / +30% / +93%** | `0.000e+00` |
| `Q3_K_x16` (15T NUMA-0, `NR=6 / 8 / 10`, v14.2 → v14.3) | `43.4 / 39.2 / 24.9 GB/s` | `54.4 / 47.6 / 37.2 GB/s` | **+25% / +21% / +49%** | `0.000e+00` |
| `Q2_K_x16` L1-prepk (15T NUMA-0, `NR=4 / 10 / 12`, v14.3 → v14.4) | v14.3 baseline | L1-prepk `1-grp {1to16}` | **+31.0% / +14.0% / +19.1%** | `0.000e+00` |
| `Q3_K_x16` L1-prepk (15T NUMA-0, `NR=8 / 10 / 12`, v14.3 → v14.4) | v14.3 baseline | L1-prepk `1-grp {1to16}` | **+4.4% / +13.0% / +45.4%** | `0.000e+00` |
| `NF4` trunk L1-prepk (15T NUMA-0, `NR=8 / 10 / 12`, v14.3 → v14.4) | `62.7 GB/s` (`NR=8`) | `71.8 GB/s` (`NR=8`) | **+14.5% / +22.8% / +29.6%** | `0.000e+00` |
| `MXFP4_x16` `NR=12` (1C 24-tok prefill, v14.5) | `gemm_wmax2=6` | `gemm_wmax2=12` + pack | **+21.1% gate/up, +44.0% down, +10.7% Ergo up** | `84,864/84,864` nz `0.000e+00` ([`test_hyper_v145_x16.cpp`](../../tools/test_hyper_v145_x16.cpp)) |
| `Q4_K_x16` (15T NUMA-0, `k=4096 c=64`, v14.5 → v14.6) | `1190 / 1944 / 1970G` (`NR=4/8/12`) | **`1321 / 2231 / 2397G`** (`304G` 1c) | **+11.0% / +14.8% / +21.7%** (**+54.3%** 1c) | `288/288` (`165,984` nz `0.000e+00`, [`test_hyper_v146_x16.cpp`](../../tools/test_hyper_v146_x16.cpp)) |
| `Q5_K_x16` (15T NUMA-0, `k=4096 c=64`, v14.5 → v14.6) | `1010 / 1238 / 1213 / 1872G` (`NR=4/8/10/12`) | **`1735 / 2279 / 2406 / 2479G`** | **+71.8% / +84.1% / +98.3% / +32.4%** | `0.000e+00` |
| `Q6_K_x16` (15T NUMA-0, `k=4096 c=64`, v14.5 → v14.6) | `1598 / 1919 / 1384G` (`NR=4/8/12`) | **`1880 / 2180 / 2162G`** (`192.7 GB/s` NR4) | **+17.6% / +13.6% / +56.2%** | `0.000e+00` |
| `MXFP4_x16` gate+up prefill (`c64 → c256`) & decode (`c64`, 15T NUMA-0, v14.6) | `2601G` prefill / `2549G` `NR10` dec | **`3907G`** prefill / **`2832G`** `NR10` dec | **+50.2% prefill / +11.1% dec** (`+18.8%` peak) | `0.000e+00` |
| Dual `gate+up` `MXFP4` (`k=5120`, 15T NUMA-0, v14.6 → v14.7) | `2771G` `c64` / `3907G` `c256` (`NR=12`) | **`3368G`** `c64` / **`4255G`** `c256` | **+21.5% dec / +8.9% prefill** (`+15.2%` `NR10`) | `137,280/137,280` nz `0.000e+00` ([`test_hyper_v147_x16.cpp`](../../tools/test_hyper_v147_x16.cpp)) |
| Dual `gate+up` `Q2_K`/`Q3_K` (`k=7168`, 15T NUMA-0, v14.7) | `2355G` / `2004G` (`NR=12`) | **`2749G`** / **`2401G`** | **+16.7% / +19.8%** (plus `nb <= 32` prefill fix) | `0.000e+00` |
| Dense `Q8_0` `prepk` (1C isolated, DeepSeek `attn_q_b` / `down`, v14.7) | `323G` (`k=1280`) / `347G` (`k=576`, `NR11`) | **`395G`** / **`495G`** (`418G` `c256`) | **+22.2% / +42.9%** (`+48.4%` peak `NR5`) | `0.000e+00` (+ 12/12 E2E GGML graph ops `0.000e+00`) |
| `NF4-prepk` `NR=16` unlock (15T NUMA-0, `k=5120 / 1280 c=64`, v14.8) | `4552G` / `5435G` (`NR=8`) | **`5722G`** / **`6256G`** (`6346G` `c256`) | **+25.7% / +15.1%** (~25.4 TFLOPS 4S) | `0.000e+00` (7/7 E2E graph ops, `85,440` nz) |
| Adaptive MoE `tile=288` (`DSV4.1` `n_out=576, E=45`, 15T NUMA-0, v14.8) | `2820G` (`t=64`) / `3295G` (`t=256`, `NR10`) | **`3489G`** (`2×288` exact) | **+23.7% vs `t=64` / +5.9% vs `t=256`** | `0.000e+00` (live DeepSeek `+5.5–8.0%`, `188.5 tok/s` pp, `43.4` cold / `74.0` warm) |

### On-load Hadamard-256 `NF4` trunk / output / DSpark repacking (and why `NF3` was rejected)
Dense trunk, output, and DSpark tensors (`Q8_0`, `Q6_K`, `BF16`) are read on every verify step regardless of MoE routing. Repacking them on load into Hadamard-256 `NF4` (`GGML_CPU_NF_TRUNK=nf4`, `GGML_CPU_NF_OUTPUT=nf4`, `GGML_CPU_NF_DSPARK=nf4`, 4.25 bpw) shrinks working-set DRAM traffic roughly 2× vs `Q8_0` and 3.75× vs `BF16`, while keeping routed MoE experts in their native lossless format (`GGML_CPU_NF_EXPS=0`).

In v14.5, an audit of `dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf` revealed that its **150.0 MiB `BF16` `fc.weight`** and `joint_proj.weight` were bypassing `GGML_CPU_NF_DSPARK=nf4` (which previously allowed `BF16` only on `markov_w2.weight`), wasting ~37% of DSpark's per-step DRAM reads. Extending `BF16 → NF4-prepk` to `fc.weight` and `joint_proj.weight` (while keeping `markov_w1.weight` un-repacked for `ggml_get_rows`) shrank `fc.weight` from **150 MiB → 40 MiB**.

**Refuted / rejected experiments:**
- **Lossy `NF3` on DeepSeek-V4.1 routed experts (Hyper v11):** cut forward pass time (`92 ms → 80 ms`), but dropped DSpark acceptance from **59.7% → 50.8%**, hurting both quality and net tok/s. Abandoned; routed experts stay 100% lossless native `MXFP4`.
- **`NF3` on Kimi trunk weights (Hyper v14.3):** microbench showed `NF3` (`42.7 GB/s @ NR=8`, `33.0 GB/s @ NR=10`) was slower per token at `NR=10` than `NF4` due to 3-bit unpack overhead. Kept `NF4`.
- **K-tiled L1-resident `MXFP4_x16` (`K_TILE = 32 / 48 / 64`, Hyper v14.6):** 15-core NUMA-0 A/B (`300/300` bit-exact) showed streaming `outs[NR]` across K-tiles did not beat full-K packing (`3,758–3,761G` vs `3,799–3,907G` at `chunk=256`); dropped K-tiling in favor of the `MOE_TILE_BATCH` 256-row clamp (`+50.2%`) and `nc >= (NR <= 5 ? 64 : 128)` pack threshold (`+6–18.8%`).

## 4. Long-context sparse attention and indexer acceleration

At 12K–28K context, sparse DeepSeek/Kimi attention shifts cost into two operators: the lightning indexer (`LIGHTNING_INDEXER`) and sparse flash attention (`FLASH_ATTN_EXT`).

1. **10× L1-resident transposed AVX-512 `LIGHTNING_INDEXER` (`ggml/src/ggml-cpu/ops.cpp`):**
   - Tiles keys into an L1-resident transposed `32k × 8h` layout with cyclic thread scheduling and AVX-512F+BW inner loops.
   - Reaches **140.6 GFLOP/s/core (99.8% of Cascade Lake FMA roofline)**, measuring **10.08×** faster on prefill and **5.60×** faster on 21K decode (**3,312/3,312** unit tests pass).
2. **4.7× sparse DSA `FA_GQA` column compaction (`GGML_CPU_FA_GQA_SPARSE=1`):**
   - Uses zero-allocation AVX-512BW mask compaction to gather only visible (non-`-inf`) KV columns before the attention tile GEMM, turning sparse DSA attention from $O(n_{\text{kv}})$ into $O(n_{\text{vis}})$.
   - Measured **4.22×** faster on 21K decode and **4.70×** faster on 21K prefill (`max_diff = 2.47e-8`).
3. **Zero-copy two-segment shared-raw `FA_GQA` (`GGML_CPU_FA_GQA_TWO_SEG=1`):**
   - On DeepSeek-V4.1 hybrid sliding+global KV caches, reads the shared raw prefix segment and local sliding segment directly without `REPEAT`/`CONCAT` materialization.
   - Eliminated 38 `REPEAT` + 38 `CONCAT` nodes (**14.7 ms → 0.073 ms**) and reduced `FLASH_ATTN_EXT` from **23.4 ms → 3.90 ms**.

On live Kimi K3.1 Pro long-context prefill (`0 → 12,288` tokens), these changes together with v14.4 kernels cut cumulative prefill from **511.88 s (24.01 tok/s) → 295.76 s (41.55 tok/s)** (**1.73×**) and flattened the `+2K` KV growth slope **8.0×** (`+9.10 s/2K → +1.15 s/2K`).

## 5. Fused architecture operators and multi-beam Markov-tree DSpark

- **Fused AVX-512F `moe_weighted_sum_op` (`src/llama-graph.cpp`):** replaces `MUL + K views + (K-1) ADDs` (**−2,944 graph nodes** on Kimi), skips zero-weight experts, and runs all 92 layers in **1.25 ms** (`nt=4`) / **2.60 ms** (`nt=8`) (`max_err = 3.07e-6` vs FP64).
- **NUMA-local replicated `res_score_W` + `<TB=1..12>` `kimi_k31_res_predot_op`:** replicates the 5.3 MiB cross-layer residual attention score matrix onto each NUMA node via `SYS_mbind` (`MPOL_BIND`), halving `res_predot` from **6.0 ms → 2.88 ms** (`nt=4`).
- **Fused `dsv4_hc_mixes` (`src/models/deepseek4.cpp`):** collapses 640 hyper-connection micro-ops/barriers per step on DeepSeek-V4.1.
- **Zero-copy 4-beam Markov-tree DSpark (`common/speculative.cpp`, `src/llama-kv-cache-dsv4.cpp`, `src/llama-memory-hybrid*.cpp`):**
  - Supports multi-beam speculative trees with zero-copy tree-KDA/GDN replay, exact tree-aware Engram hashing, compressed tree-KV masks, and in-place `seq_rm_tree` rollback (eliminating full recurrent-state checkpoint replay).
  - Evaluates `--spec-draft-p-min` against the combined probability of all distinct root children (`sum_root_cond_p`) rather than beam-0 alone, avoiding premature aborts when probability splits across beams.
  - Combines suffix n-gram extension (`ngram-mod`) with DSpark (`draft-dspark`) and exposes live runtime tuning via `GGML_DSPARK_CTL`.
- **Zero-row `SIGFPE` guard (`ggml/src/ggml-cpu/repack.cpp`, `src/llama-graph.cpp`):** prevents `nth / n_rows` division by zero when `crop_before_nextn` emits a 0-output ubatch on long Qwen4 prompts (>1024 tokens).
- **Prompt-tail pooling guard (`src/llama-graph.cpp`, `tools/server/server-context.cpp`):** resets speculative confidence via a prompt-batch sentinel + RAII guard so `moe_spec_pool_select_op` never runs on prompt suffix chunks or leaks state across requests.

## 6. Validation boundaries and limits

- **Hardware specificity:** The AVX-512 VNNI kernels target Intel Cascade Lake-SP or newer (`-DGGML_AVX512_VNNI=ON`). Machines without AVX-512 VNNI will fall back to scalar/generic paths and will not reproduce these speeds.
- **Bit-exactness scope:** All `x16` GEMM/GEMV rewrites (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `MXFP4`, `Q8_0`, `NF4`) are verified nonzero and bit-exact (`0.000e+00` after `ggml_cpu_init()`) against their respective single-column GEMVs. Enabling `GGML_CPU_NF_TRUNK=nf4` / `NF_OUTPUT=nf4` / `NF_DSPARK=nf4` changes weights from `Q8_0`/`BF16` to Hadamard-256 `NF4` at load time; enabling `ENABLE_MOE_POOL=1` on Kimi trades exact per-token middle-layer KDA routing for shared batch expert pooling and is **off by default** in [`profiles/launch-kimi-k31-pro.sh`](../../profiles/launch-kimi-k31-pro.sh).
- **Cross-model & checkpoint scope:** DeepSeek-V4.1-Flash (16B active, 400 GiB footprint) and Kimi-K3.1-Pro-General (`1.758T` expert-pruned derivative of Moonshot's `2.8T` checkpoint, retaining full `~104–105B` active parameters/token, 646 GiB footprint) have different active byte footprints, draft acceptance profiles, and context depths. See the individual model guides for exact metadata, workloads, and caveats:
  - [DeepSeek-V4.1-Flash-1214 guide](../models/deepseek-v41-flash-1214.md)
  - [Kimi K3.1 Pro guide](../models/kimi-k31-pro.md)
