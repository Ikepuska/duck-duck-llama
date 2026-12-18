# Duck Duck Llama

**Zero-GPU CPU inference for frontier 100B–1.76T sparse MoE LLMs on multi-socket Linux servers.**

[![Verify repository](https://github.com/InfoSystemic/duck-duck-llama/actions/workflows/verify.yml/badge.svg)](https://github.com/InfoSystemic/duck-duck-llama/actions/workflows/verify.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Proven on commodity server hardware with zero GPUs:**
> On an older, ~$5,000 four-socket DDR4-2400 server (Lenovo ThinkSystem SR950, 4× Xeon Gold 6242, 755 GiB RAM), this `llama.cpp` / GGML engineering stack (**SR950 Hyper v15.5**) runs **DeepSeek-V4.1-Flash-1214 (`748B-A16B`, Artificial Analysis Intelligence Index `41` & `#1` open-weights Coding Agent `48.99`, unpruned lossless native `MXFP4` experts + `Q5_K` Engram, native `256K` lossless `f16` KV = `0.80 GiB` + `< 1 s` persistent NVMe KV workspace snapshots) at 41.2–46.3 tok/s cold** (C++20 / Rust coding & parallel tool calling, **42.3–61.3 tok/s** cold with zero-AllReduce LoRA, **33.8 tok/s** at 5.4K with a 122-site 3D-MoE LoRA, **38.8 tok/s** at `53.7K` ctx, **33.3 tok/s** at `79.6K` ctx, **35.4 tok/s sustained over 8,026 tokens — `61.9 tok/s` bursts — even at `88.9K` context with rank-2 LoRA at `temp=1.0` & exact `tree_margin=1.0`**, **23.4–27.4 tok/s** past **`109K` context**, **59.2–74.0 tok/s** warm, **`238.9 tok/s`** cold 5.4K prefill, **`235.1 tok/s`** at `32.8K`, **`227.8 tok/s`** cold `0 → 51.5K`, and **`216.0 tok/s` cumulative cold `0 → 79.6K` (`227.0 tok/s` ubatch compute rate even at `87.5K` context!)**) — and **`Kimi-K3.1-Pro-General` (`1.76T` non-uniformly expert-pruned derivative of Moonshot's `2.8T` checkpoint, retaining the full `~104–105B` active parameters/token, ~646 GiB in RAM) at 9.4 tok/s exact and 15.3–25.6 tok/s** with opt-in selective pooling.
>
> **Empirical 3-way unsaturated public benchmark proof ([full study](benchmarks/lossless-mxfp4-vs-pruned-q2k-20261215.md)):** Across `40` frozen public tasks (`SimpleQA`, `SuperGPQA-Hard` 10-choice, `BBEH`, `AIME/HMMT 2026`, `BigCodeBench-Hard`) on the exact same 755 GiB server, unpruned lossless `MXFP4` **DeepSeek-V4.1-Flash-1214 (AA 41)** scored **`17/40` (`42.5%`, `55.8 min`)**, beating both lossless `MXFP4` **Amazon Ergo 1.1T (AA 38)** (**`12/40` = `30.0%`, `235.3 min`**, `7–2` unique wins) and 37%-pruned `Q2_K/Q3_K` **Kimi-K3.1-Pro-General** (**`7/40` = `17.5%` strict, `186.0 min`**, `10–0` unique wins).
>
> **And the architecture extends well beyond one machine:** the same multi-socket NUMA tensor parallelism, bit-exact AVX-512 VNNI kernels, sparse flash attention, and multi-beam tree speculation apply to **2-, 4-, and 8-socket Intel Xeon and AMD EPYC Linux servers**, **modern DDR5 systems (600–2,400+ GB/s)**, **private/air-gapped enterprise deployments**, **local coding agents**, and **hybrid CPU-RAM + GPU rigs**.

[Quick start](#quick-start) · [Before vs. after](#what-software-engineering-unlocked) · [Core capabilities](#core-capabilities) · [Measured results](docs/results.md) · [Hardware sizing & deployment](docs/hardware-sizing-and-deployment.md) · [Env var reference](docs/environment-variables.md) · [Engineering write-up](https://infosystemic.com/articles/deepseek-v41-and-kimi-k31-cpu-inference/) · [FAQ](#frequently-asked-questions)

---

## Why this matters: breaking the VRAM wall for sparse MoE LLMs

Frontier open-weight models — **DeepSeek-V4.1-Flash (748B-A16B)**, **Kimi K3.1 Pro (1.76T)**, **MiMo-V2.6-Pro (1.02T)**, **GLM-5.3**, and **Qwen4** — are sparse **Mixture-of-Experts (MoE)** architectures. They require **200–700+ GiB** of memory just to load, yet activate only a small fraction of their parameters per token.

That creates a dramatic hardware asymmetry ([full economics & active-bytes breakdown](docs/case-for-cpu-multichannel.md)):

| Platform | Approximate Street Cost | Usable Memory | Aggregate Bandwidth | Cost per GiB | Can hold 748B DeepSeek or 1.76T Kimi? |
| --- | ---: | ---: | ---: | ---: | --- |
| Consumer flagship GPU (32 GiB VRAM) | ~$7,000 | 32 GiB | ~1,800 GB/s | ~$219 / GiB | No (needs 16–24 cards / $112k+) |
| Used 4-socket DDR4 server (24 channels) | ~$5,000 | **755 GiB** | **360–435 GB/s** | **~$7 / GiB** | **Yes — 36–40 tok/s DeepSeek, 15–25 tok/s Kimi** |
| Modern 2-/4-socket DDR5 Xeon / EPYC | Enterprise | **512 GiB–4 TiB** | **600–2,400+ GB/s** | Multi-channel DRAM | **Yes — higher bandwidth, fewer hops** |

**Memory capacity is ~30× cheaper in multi-channel server RAM than in GPU VRAM — so why did stock CPU inference still crawl at 1–2 tok/s?**

Because stock CPU inference stacks were never engineered for multi-socket NUMA sparse MoE serving:
1. Upstream `llama.cpp` has **no multi-device CPU tensor parallelism** — multi-socket servers suffer severe cross-socket memory traffic and single-node bottlenecks.
2. Multi-column AVX-512 kernels **spill ZMM registers and stall on Port-0 `vpmulld`**, collapsing throughput 4× below DRAM bandwidth during speculative verification and prefill.
3. Cross-socket MoE reductions ship **16× too many bytes** across UPI/xGMI interconnects, and **LoRA adapters break or trigger extra AllReduces** under tensor parallelism.
4. At 12K–128K agent context lengths, **sparse-attention indexers and uncompacted KV scans** dominate runtime and make decode fall off a cliff.

**Duck Duck Llama** fixes every one of these bottlenecks in a single, reproducible, MIT-licensed `llama.cpp` patch (`b13005`) backed by bit-exact unit tests, hardware DRAM counter evidence, parameterized launchers, and honest negative results.

---

## What software engineering unlocked

Every leap below happened in software on the **exact same 0-GPU four-socket DDR4 host**:

| Model & challenge | Starting point | After Duck Duck Llama engineering | Real-world leap |
| --- | --- | --- | --- |
| **DeepSeek-V4.1-Flash (`748B-A16B`, AA `41` · `#1` open Coding Agent `48.99`, `256K` native `f16` KV)** | `1.80 tok/s` Sept 2026 short-ctx prototype; `17.55 tok/s` early Hyper v8 (`1017`); `130.1 tok/s` `0→53K` prefill & `18.4–19.6 tok/s` live `66K` chat (v15.0) | **`41.22–46.33 tok/s`** cold stock / **`61.27 tok/s`** cold abliterated LoRA (**`38.84 tok/s`** at `53.7K` ctx, **`33.34 tok/s`** at `79.6K` ctx, **`35.40 tok/s`** sustained over `8,026` tok at **`88.9K`** ctx w/ LoRA & `temp=1.0`, **`23.4–27.4 tok/s`** past **`109K`** ctx, **`59.2–74.0`** warm) & **`238.9 tok/s`** cold 5.4K prefill (**`235.1`** at `32.8K`, **`227.82`** cold `0→51.5K`, **`215.99 tok/s`** cold **`0→79.6K`**!) on `1214` (Hyper v14.5–v15.5) + **`994 ms`** NVMe KV restore for `53.7K` tok (`1.15 s` for `81K` tok, `99.9%` prefill skip); **`17/40` (`42.5%`)** on 5 unsaturated public suites (**`10–0`** vs pruned Kimi, **`7–2`** vs lossless Ergo 1.1T) | Unpruned lossless `MXFP4` experts + `Q5_K` Engram + `256K` native lossless `f16` KV at **23–74 tok/s** decode (even at `80K–109K` ctx!), **216–239 tok/s** cold prefill out to `80K`, & `~1 s` persistent NVMe workspace restore on 0 GPUs ([guide](docs/models/deepseek-v41-flash-1214.md) · [3-way quality proof](benchmarks/lossless-mxfp4-vs-pruned-q2k-20261215.md)) |
| **Kimi-K3.1-Pro-General (`1.76T` pruned from `2.8T`; `~104–105B` active, ~646 GiB in RAM)** | `~9.1–9.4 tok/s` exact baseline; `511.9 s` (`24.0 tok/s`) `0→12K` prefill (`+9.10 s / +2K` KV) | **`15.30–15.93 tok/s`** 11-task mean (**`25.63 tok/s`** coding) at matched `10/11` accuracy under opt-in `12/16` KDA pooling; **`295.8 s` (`41.6 tok/s`)** `0→12K` prefill (`+1.15 s / +2K` KV) | **`1.73×` faster 12K prefill**, **`8.0×` flatter long-context slope**, **9.4 exact / 15–25 tok/s** on the 1.76T expert-pruned checkpoint ([metadata & guide](docs/models/kimi-k31-pro.md)) |
| **MiMo-V2.6-Pro-RL (1.02T MoE, 518 GiB)** | `1.56 tok/s` matched `speed` baseline (`1.03` math-thinking); `1.98 tok/s` at `64K` context | **`7.94 tok/s`** matched 4-way NUMA TP (`speed` prompt); **`8.8–26.9 tok/s`** with DFlash block drafter (**`16.3`** code); **`6.36 tok/s`** at `64K` context | **`5.09×` matched speedup** from NUMA TP alone (`1.56 → 7.94 tok/s`); **`3.2×`** at `64K` context ([guide](docs/models/mimo-v26-pro.md)) |
| **Multi-socket scaling (1 → 4 sockets)** | `6.37 tok/s` (1 socket) | `16.63 tok/s` (2 sockets) → **`25.94 tok/s`** (4 sockets) | **`4.07×` multi-socket scaling**; independently reproduced on a **2-socket Xeon Silver** host ([report](docs/independent-verification.md)) |

---

## Core capabilities

### 1. Multi-socket NUMA tensor parallelism & collective elimination
- **Per-socket `CPU-NUMA` devices:** exposes each Linux NUMA node (`CPU-NUMA0`, `CPU-NUMA1`, ...) with strict `mbind()` memory placement, pinned per-socket worker pools, and 64-aligned FFN sharding (`meta_fused_reduce` cut from `8.86 → 1.91 ms` on DeepSeek-V4.1).
- **16× smaller MoE AllReduces:** delays `PARTIAL` reduction past linear `ffn_moe_out` / `mtp_ffn_moe_out` expert summation (shape-guarded for per-expert post-norm architectures), cutting 1024-token prefill reductions **3.20×** (`2,094 → 655 ms`) and reaching the UPI latency floor (`25.5 µs`/call across 394 calls on Kimi).
- **Non-temporal streaming collectives & adaptive spin-yield:** avoids polluting local LLC with remote socket copies (`GGML_META_REDUCE_NT=1`), raises the 4-thread reduction ceiling to `98,304` floats, and yields cleanly past 8,192 barrier spins (~400 µs).

### 2. Zero-AllReduce META TP LoRA (2D + 3D MoE hot-swappable adapters under `--split-mode tensor`)
- Exploits exact linearity — $B \cdot \sum_s (A_s x_s) = \sum_s (B \cdot A_s x_s)$ — to absorb low-rank (`r <= 64`) `MIRRORED` LoRA `B` projections on both 2D `MUL_MAT` and 3D MoE `MUL_MAT_ID` directly into the `PARTIAL` stream before existing base-layer reductions, re-running branch absorption across `moe_weighted_sum` so all 4 branches (`ffn_down_exps + lora_exps → moe_weighted_sum + ffn_down_shexp + lora_shexp`) collapse into **1 single AllReduce** ([4-device test](tools/test_hyper_v149_meta_lora.cpp)).
- Runs multi-layer 2D and 122-site 3D-MoE LoRA adapters across all four NUMA sockets with **0 extra AllReduces**, supporting instant per-request hot-swap via `--lora-init-without-apply --lora-scaled`.

### 3. Zero-spill L1-prepacked AVX-512 VNNI kernels (`NR = 1..16` `NF4`/`MXFP4`/`Q8_0`, `NR = 1..12` `K`-quants, bit-exact `0.000e+00`)
- Eliminates the 4.2× speculative/prefill compute collapse across **every** `x16` quantization format — `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `MXFP4`, and Hadamard-256 `NF4` — via:
  - Once-per-matmul **L1 activation prepacking** (`GGML_CPU_NF_PREPK=1`, `GGML_CPU_NF_PREPK_3D=1` for 3D batched attention, `GGML_CPU_Q8K_PREPK=1`, `GGML_CPU_Q8K_PREPK_DENSE=1`, and tuned stack auto-prepack on `MXFP4_x16`/`Q8_0_x16`) removing scattered pointer chasing;
  - **Zero inner-loop ZMM stack spills** (verified via `objdump`), zero `vpmulld` on `Q4_K`/`Q2_K`/`Q3_K`/`NF4`, and `vpmaddwd` bias/min reductions on `Q4_K`/`Q5_K`/`Q6_K`;
  - **4 KiB page-crossing `_MM_HINT_T1` software prefetch** on routed MoE streams;
  - **2.0×–2.4× wider `MXFP4_x16` / `Q8_0_x16` / `Q4_K` / `Q5_K` prefill tiles** (`gemm_wmax2 = 12`, plus `MOE_TILE_BATCH` 256-row clamping in Hyper v14.6).
- **Measured bit-exact gains (`max_diff = 0.000e+00` vs single-column GEMV across `165,984/165,984` nonzero outputs):** `+24%` to `+93%` on `Q2_K`/`Q3_K`, `+14.5%` to `+29.6%` on `NF4` trunk, `+21.7%` `Q4_K` / `+98.3%` `Q5_K` / `+56.2%` `Q6_K` (`192.7 GB/s` at `NR=4`) on 15 cores, and `+50.2%` on 15-core `MXFP4` gate+up prefill / `+11.1%` (`+18.8%` peak) on decode tiles ([288-case C++ regression test](tools/test_hyper_v146_x16.cpp) · [144-case v14.5 test](tools/test_hyper_v145_x16.cpp)).

### 4. Lossless-expert working-set compression
- Repacks bandwidth-heavy dense trunk, output head, and DSpark drafter matrices (`Q8_0`, `Q6_K`, `BF16` — including DSpark's 150 MiB `BF16` `fc.weight` → 40 MiB in v14.5) to Hadamard-256 `NF4-prepk` at load time (`4.25 bpw`) while keeping routed MoE experts **100% lossless native `MXFP4` / `Q2_K` / `Q3_K`** (`GGML_CPU_NF_EXPS=0`).

### 5. Long-context `256K` sparse attention, lossless fusions & physical MoE DSpark calibration (Hyper v15.0–v15.5)
- **Zero-copy indexed two-segment sparse prefill `FA_GQA` (Hyper v15.0):** caches per-`topk_src` sorted indices once per indexer source (`8×` instead of `38×`) and gathers directly from strided `F16` compressed KV (`ggml_flash_attn_ext_two_seg_idx`), eliminating `38×` KV copies, `38×` mask fills/concats, and `NR`-union key blowup — **4.35×–4.64× faster** (`121.6 → 26.2 ms` at `N_COMP=32K`, flat $O(1)$ scaling, `max_diff = 2.24e-8`; [`test_hyper_v150_sparse_prefill.cpp`](tools/test_hyper_v150_sparse_prefill.cpp)).
- **4-socket head-sharded `LIGHTNING_INDEXER` + cached FP16 candidate-block pre-mask (Hyper v15.0):** shards the 32 indexer heads (`8/socket`) across all 4 NUMA nodes on top of the **10× L1-resident transposed AVX-512 kernel** (`140.6 GFLOP/s/core`, 99.8% FMA roofline), and pre-builds `cand_kq_mask` once at layer 24 for layers `24..36` so masked 32-key tiles skip in one AVX-512 instruction — **4.07×** faster 32K decode (`2.71 → 0.67 ms`) and **2.47×** faster chunked 32K prefill (`0` mask mismatches, [`test_hyper_v150_meta_indexer.cpp`](tools/test_hyper_v150_meta_indexer.cpp)).
- **Hyper v15.1 `256K`-ready lossless kernel & fusion suite ([`test_hyper_v151_kernels.cpp`](tools/test_hyper_v151_kernels.cpp), `25/25 ALL_PASS`):**
  - `65.8×` 15-thread AVX-512 `POOL_1D` max-pool (`2,838 → 43.1 µs` at `256K`, `0.757 → 0.019 ms` live at `86K`, `0` bit diffs), `7.9×–10.5×` group-parallel striped radix exact `TOP_K` (`3.615 → 0.875 ms` live at `86K`, `0` bit diffs), and zero-cast F16 sparse decode gather (`-40` barriers/step, `2.85×` faster live).
  - `4.2×–5.1×` fused 15-thread low-rank LoRA (`-240` barriers/step on rank-2 80-site adapters, `3.25 → 0.67 ms` live), `4.2×–7.1×` exact AVX-512 `ROPE`/`ROPE_BACK`, unified fused `RMS_NORM + W_T[K,32] hc_f16` (decode + prefill, `10×` less prefill DRAM traffic), `2.1×` 16-row-interleaved exact BF16 router SGEMM + balanced K-split decode, token-parallel non-temporal `DSV4_HC_POST`/`PRE`, and split-gate/up + 2D prefill `x16` load balancing (`-320` barriers/step live, keeping `nt=4` step at **`71.26 ms` at `86K` context w/ LoRA** — virtually flat vs `71.10 ms` at `2K` stock!).
  - **Physical MoE DSpark Dinkelbach calibration (`0.20/0.22`, `best_k=0`, `tree_margin=1.0`, `65,536`-tok suffix n-gram):** aligning `cost_alpha` to real MoE verify scaling (`T(4)/T(1) ≈ 1.75×`) stopped low-confidence over-drafting at `temp=1.0`, lifting live **`88.9K`-context** generation from **`19.9 → 35.40 tok/s`** sustained over `8,026` tokens (`74.6%` exact draft acceptance, `61.9 tok/s` bursts) and **`23.4–27.4 tok/s`** past **`109K` context** inside the new **`256K` native lossless `f16` KV window (`0.80 GiB`)**.
- **Hyper v15.2 – v15.3 K-outer L2-tiled `LIGHTNING_INDEXER`, 16-head AVX-512 `two_seg_idx`, flat/K-split `RMS_NORM` & NT `ffn_moe_out` ([`test_hyper_v153_kernels.cpp`](tools/test_hyper_v153_kernels.cpp), `13/13 ALL_PASS`):**
  - K-outer cyclic `LIGHTNING_INDEXER` prefill (`TB_OUTER` up to `128`, reverse causal scan) eliminates `32×` redundant `K_idx` DRAM reads/transposes (`1.33×–1.81×` faster at 128K, `max_err <= 1.90e-6`), while 16-head AVX-512 `two_seg_idx` sparse prefill (`T=64`, L1D `d0+=64` blocking, `P@V` prefetch; `1.35×–1.36×` on 15 cores, `max_abs <= 3.35e-8`), flat contiguous 3D / 4× AVX-512 `RMS_NORM` (`1.92×` on 3D `q_norm`, `0.00e+00`), and non-temporal `_mm512_stream_ps` `moe_weighted_sum_op` (`1.74×` live at 44K: `112.8 → 64.7 ms`) push live DeepSeek-V4.1-Flash-1214 prefill to **`238.9 tok/s`** cold 5.4K and **`231.9 tok/s`** at `42.2K` context (`31.65 tok/s` decode @ `42K`, `-2.9%` drop across 38K tokens).
- **Hyper v15.4 Fused `MUL_MAT_ID(ffn_down_exps) + moe_weighted_sum` & Persistent NVMe KV Snapshots ([`test_hyper_v154_moe_down.cpp`](tools/test_hyper_v154_moe_down.cpp), `7/7 ALL_PASS`):**
  - Fuses `MUL_MAT_ID(ffn_down_exps)` directly into `CUSTOM(moe_weighted_sum / ffn_moe_out)` inside `tensor_traits_x16` (`GGML_CPU_FUSED_MOE_DOWN=1`) with parallel once-per-expert `MXFP4` `ypk` packing (`10×` fewer packs), L2-resident (`<= 768 KiB`) accumulators + non-temporal `_mm512_stream_ps` write-out, and in-register AVX-512 weighted FMA epilogues — eliminating `120 MiB/layer` intermediate write+read (`14.4 GiB`/ubatch) and `40` barriers/step (`1.20×–1.22×` on 15-core 1,024-tok prefill, `1.16×–1.23×` bit-exact on 5-tok verify; live `F+1:ffn_down_exps` `497.9 → 429.9 ms` = `-68.0 ms`/ubatch vs v15.3, cold `0 → 51.5K` prefill **`227.82 tok/s`**, cold C++20 LoRA **`61.27 tok/s`**), paired with verified `--slot-save-path` persistent NVMe KV snapshots (`53,725` tok / `206.6 MiB` saved in **`217 ms`**, restored in **`994 ms`** with **`99.9%` true prefill skip**).
- **Hyper v15.5 AVX-512 512-Bucket CompressStore Prefill `TOP_K`, Fused `MUL_MAT+PERMUTE+CONT` (`attn_output_a`) & Adaptive L2 Dense Prefill Chunking ([`test_hyper_v155_kernels.cpp`](tools/test_hyper_v155_kernels.cpp), `10/10 ALL_PASS`, `0` bit diffs):**
  - Vectorizes prefill `TOP_K` (`nr > 2*nth`, `ne00 >= 1024`) with 16-wide AVX-512 512-bucket histogram + `_mm512_mask_compressstoreu_epi32` + 8-bit fine radix sub-pass (**`3.66×–5.50×`** on 15 cores, **`3.00×`** vs v15.4, `0` bit diffs), fuses `{MUL_MAT, PERMUTE(0,2,1,3), CONT}` via overlap-guarded strided `x16` output (`GGML_CPU_MM_PERM_CONT_FUSION=1`, cutting `CONT` calls `65 → 26` and saving `39–40` barriers/step), and adapts dense prefill row chunking (`64/128/256`, `<= 384 KiB` L2 weight tile with `(nr0 / pow_c) * ne02 >= nth`, `GGML_CPU_X16_PREFILL_CHUNK_OPT=1`; **`1.20×`** `attn_output_a`, **`1.05×–1.09×`** `attn_q_b`/`attn_output_b`/`ffn_down_shexp`, `0` bit diffs). Live 748B DeepSeek-V4.1-Flash-1214: cold **`0 → 79,599`-tok (`80K`)** prefill at **`215.99 tok/s`** (`368.5 s`, `+25.6%` vs v15.1 `76.6K`), **`227.0 tok/s`** `1,024`-tok ubatch compute rate even at **`87.5K` ctx** (`4,511 ms`, `fused_skips: 494 → 572`), **`33.34 tok/s`** decode @ `79.6K` (`32.60 tok/s` @ `81K`), and `81K` NVMe KV snapshot save/restore in **`342 ms / 1.15 s`**.
- **Live 51.5K–80K full-model prefill impact on 748B DeepSeek-V4.1-Flash-1214:** matched `0 → 53,157` cold prefill drops **`408.5 s (130.1 tok/s) → 281.9 s (188.5 tok/s)` (`+44.9%`, `-126.6 s` saved)** in v15.0, climbing further to **`238.9 tok/s`** cold 5.4K, **`235.1 tok/s`** at `32.8K`, **`227.82 tok/s`** cold `0 → 51.5K` in v15.4, and **`215.99 tok/s`** cold **`0 → 79.6K`** in v15.5 (`210–216 tok/s` marginal across `53K–78K`, `5.82×+` flatter long-context slope).
- **Sparse DSA `FA_GQA` compaction & F32-accumulated split-KV `FA_GQA`:** zero-allocation AVX-512BW mask compaction drops masked sparse attention from $O(n_{\text{kv}})$ to $O(n_{\text{vis}})$ (**4.70×** prefill, **4.22×** decode at 21K on Kimi), while F32-accumulated split-KV `FA_GQA` runs **14×** faster on verify-shaped GQA batches and cuts upstream FP16 V-accumulation error from `4e-2 → 1e-6` ([upstream candidate](docs/upstream-candidates.md)).

### 6. Multi-beam Markov-tree speculative decoding & fused model ops
- **Zero-copy 4-beam Markov-tree DSpark:** tree-KDA/GDN replay, exact tree-Engram hashing, compressed tree-KV masks, in-place `seq_rm_tree` rollback, `sum_root_cond_p` multi-branch gating, suffix n-gram hybrid tail extension, and live runtime tuning via `GGML_DSPARK_CTL`.
- **Full drafter ecosystem:** also supports DFlash block drafters (MiMo-V2.6-Pro), detached/embedded MTP (Qwen, GLM), and mathematically exact coupled Gumbel-max sampling.
- **Fused architecture operators:** AVX-512 `moe_weighted_sum` (−2,944 graph nodes on Kimi), NUMA-replicated `res_predot` (halving score dot latency), and fused `dsv4_hc_mixes` (−640 barriers/step).

### 7. Hard-won production reliability fixes & safety tools
- **Pre-launch GGUF & `--ple` validator ([`tools/check_gguf.py`](tools/check_gguf.py)):** validates shard completeness, split headers, truncation, and refuses `MXFP8` `--ple` Engram files whose ggml type `43` collides with `F8_E4M3` in upstream `llama.cpp`.
- **Correctness bug fixes included in `b13005` Hyper v14.5:** zero-row `SIGFPE` guard for Qwen4 `crop_before_nextn` on >1024-token prompts; prompt-tail MoE pooling & stale speculative-confidence leak guard across requests; F32 ViT projector fix for SwiGLU `1.1e5` FP16 overflow; relaxed XML tool-call parser; `seq_rm` bounded scan.

---

## Beyond SR950: broader hardware & real-world use cases

Because the NUMA backend, `x16` VNNI kernels, and parameterized profiles make zero assumptions about one vendor chassis, the stack applies directly to:

- **2-socket homelab & SMB servers** (2× Xeon Cascade Lake / Ice Lake or EPYC with 256–512 GiB RAM): override `DEVICES=CPU-NUMA0,CPU-NUMA1` and `TENSOR_SPLIT=1,1` — already [independently reproduced on a 2-socket Xeon Silver host](docs/independent-verification.md).
- **Modern 2-/4-/8-socket DDR5 servers** (Intel Xeon Sapphire/Emerald/Granite Rapids and AMD EPYC Genoa/Turin): native AVX-512 VNNI with **600–2,400+ GB/s** aggregate DDR5 bandwidth and fewer cross-socket hops.
- **Private & air-gapped enterprise AI:** deploy 500B–1T+ open-weight reasoning/coding models on existing high-RAM datacenter racks with zero cloud egress and zero multi-GPU procurement.
- **Zero-cloud local coding agents:** multi-turn agent loops hit `98.7%` KV cache reuse at 28.5K context while executing parallel tool calls at **36.5 tok/s** and structured code generation at **25.6–40.4 tok/s**.
- **Hybrid CPU-RAM + modest GPU rigs:** keep bulk MoE experts in cheap multi-channel NUMA RAM while offloading dense/prefill paths to a single GPU.

See [**Hardware Sizing, Deployment Patterns & Troubleshooting**](docs/hardware-sizing-and-deployment.md) for RAM sizing matrices (128 GiB → 768 GiB+), topology checklists, and common fixes.

---

## Measured model portfolio

All figures below were measured on the reference 4-socket DDR4-2400 host (0 GPUs). Each row has its own quantization, context depth, and workload; they are **not** a cross-model leaderboard ([methodology](docs/methodology.md)).

| Model | Resident scale | Engine stack | Measured performance | Guide |
| --- | --- | --- | --- | --- |
| **DeepSeek-V4.1-Flash-1214 / 1017** | 748.5B total (551.9B + 196.6B Engram; 16B active, ~400 GiB RAM, `256K` `f16` KV = `0.80 GiB`) | Hyper v14.5–v15.3 (`b13005`), `16`-col lossless `MXFP4` dual `gate+up` (`2×288`), `16`-col `NF4-prepk`, `Q5_K` `--ple`, fused zero-AllReduce LoRA, 16-head AVX-512 `two_seg_idx` + K-outer 4-socket `LIGHTNING_INDEXER` + `65.8×` `POOL_1D` / `10.5×` radix `TOP_K` / zero-cast F16 gather / unified `RMS_NORM+W_T hc_f16` / `2.1×` BF16 router SGEMM / NT `ffn_moe_out`, exact `0.20/0.22` 4-beam DSpark | **41.2–46.3 tok/s** cold code/tools (**46.3** C++20 LRU, **43.4** Rust SPSC, **42.3–44.4** w/ LoRA, **31.7** @ 42K, **35.4** sustained @ **`88.9K`** ctx w/ LoRA `temp=1.0`, **23.4–27.4** past **`109K`** ctx, **59.2–74.0** warm); **`238.9 tok/s`** cold 5.4K prefill (**`231.9`** @ `42.2K`, **188.5** to 53K, **172.0** to 76.6K w/ LoRA); `1017` cold 16-task **34.00 tok/s** (15/16) | [DeepSeek guide](docs/models/deepseek-v41-flash-1214.md) |
| **Kimi-K3.1-Pro-General** | 1.758T pruned derivative of Moonshot's 2.8T (`536–896` experts/layer; full ~104–105B active, ~646 GiB RAM, `dio`) | Hyper v14.3–v14.8 (`b13005`), L1-prepk `Q2_K`/`Q3_K` (`nb<=32` + dual `2×256`)/`16`-col `NF4`, 10× indexer, 4.7× sparse DSA `FA_GQA`, 4-beam DSpark | **15.3–15.9 tok/s** 11-task mean (**25.6** code, opt-in `12/16` pool @ matched 10/11; **9.4** exact); **41.6 tok/s** `0→12K` prefill (**1.73×**, **8.0×** flatter slope) | [Kimi K3.1 Pro](docs/models/kimi-k31-pro.md) |
| **MiMo-V2.6-Pro-RL** | 1.02T (42B active, 518 GiB) | 4-way NUMA TP + DFlash block drafter + split-KV `FA_GQA` + F32 vision | **8.8–26.9 tok/s** (**16.3** code; **7.94** raw vs **1.56** matched single-node = **5.09×**); **6.4 tok/s** @ 64K; vision/audio/tools verified | [MiMo-V2.6-Pro](docs/models/mimo-v26-pro.md) |
| **GLM-5.3-Flash** | MoE Q4 / Q8 + MTP2 | 4-socket NUMA TP + 17 decode-series patches (blocked indexer, coupled sampling) | **19.8–20.6 tok/s** @ 4K (**12.6** @ 128K); Q8 raw **239–241 GB/s** counter-measured DRAM | [GLM-5.3-Flash](docs/models/glm-flash.md) |
| **Qwen3.8-Flash-Next & Qwen4-35B-A3B** | Sparse MoE + MTP + Vision (`UD-Q6_K_XL`) | Hyper v14.9 zero-spill `Q6_K`/`Q5_K`/`Q4_K` + `16`-col `Q8_0`/`MXFP4` + dense `Q8K`/`Q8_0` `prepk` + adaptive dual `gate+up` + optional SMT co-residency | **21.5–24.4 prose / 28.5–31.6 code tok/s** (Qwen3.8 Q6/MTP4); Qwen4 co-resident **231.97 tok/s** cold 4.3K prefill (**+9.8%** vs v14.5) & **32.5–39.9 tok/s** decode | [Qwen guide](docs/models/qwen-flash-next.md) · [Qwen4 launcher](profiles/launch-qwen4-35b-a3b.sh) |

Full table (including [GLM-5.3 Full](docs/models/glm-full.md), [historical native DeepSeek](docs/models/deepseek-v41.md), Qwen-Image-2.1 on CPU, and component microbenchmarks): [**Recorded results**](docs/results.md).

---

## Quick start

### 1. Build the unified Hyper v15.5 engine (`llama.cpp` `b13005`)

On a Linux host with AVX-512 VNNI (`-DGGML_OPENMP=OFF` prevents OpenMP threads from contending with per-socket NUMA worker teams):

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 0a069810e605f3d5486bfea489164dba46647614
git apply --check /path/to/duck-duck-llama/patches/llama.cpp-b13005-sr950-hyper-v15.5.patch
git apply /path/to/duck-duck-llama/patches/llama.cpp-b13005-sr950-hyper-v15.5.patch

cmake -S . -B build-hyper \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_OPENMP=OFF \
  -DGGML_AVX512_VNNI=ON \
  -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_SERVER=ON
cmake --build build-hyper -j --target llama-server
```

### 2. Validate weights and launch (2-socket, 4-socket, or larger NUMA host)

Set `THREADS` to `physical_cores_per_socket - 1`, and set `DEVICES` / `TENSOR_SPLIT` to match your host's NUMA nodes:

```bash
# Pre-launch GGUF + --ple metadata check (zero tensor reads; guards against MXFP8 type-43 collision)
LLAMA_SERVER=/path/to/build-hyper/bin/llama-server \
MODEL=/path/to/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf \
ENGRAM=/path/to/DeepSeek-V4.1-Flash-1214-engram-Q5_K.gguf_file \
DRAFT=/path/to/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
./profiles/launch-deepseek-v41-flash-1214.sh --check

# Launch on 127.0.0.1:8080 (for 2-socket hosts, add: DEVICES=CPU-NUMA0,CPU-NUMA1 TENSOR_SPLIT=1,1)
LLAMA_SERVER=/path/to/build-hyper/bin/llama-server \
MODEL=/path/to/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf \
ENGRAM=/path/to/DeepSeek-V4.1-Flash-1214-engram-Q5_K.gguf_file \
DRAFT=/path/to/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
./profiles/launch-deepseek-v41-flash-1214.sh
```

Other ready-to-run parameterized profiles: [Kimi K3.1 Pro](profiles/launch-kimi-k31-pro.sh) · [Qwen4-35B-A3B](profiles/launch-qwen4-35b-a3b.sh) · [Any-socket GLM Flash JSON](profiles/glm-flash-any-sockets.json) · [Full environment variable reference](docs/environment-variables.md).

### 3. Verify the repository without model weights

```bash
git clone https://github.com/InfoSystemic/duck-duck-llama.git
cd duck-duck-llama
python3 tools/check_repository.py
python3 tools/search_archive.py engram --kind notes --limit 10
```

`check_repository.py` checks all SHA-256 manifests, catalog integrity, Python syntax, local documentation links, and portable regression tests without starting a model. See [reproduction](docs/reproducing.md) for full engine reconstruction and C++ kernel unit tests ([`tools/test_hyper_v154_moe_down.cpp`](tools/test_hyper_v154_moe_down.cpp) · [`tools/test_hyper_v153_kernels.cpp`](tools/test_hyper_v153_kernels.cpp) · [`tools/test_hyper_v151_kernels.cpp`](tools/test_hyper_v151_kernels.cpp) · [`tools/test_hyper_v145_x16.cpp`](tools/test_hyper_v145_x16.cpp)).

> Note: the repository's history was rewritten on 2026-09-24 as part of a privacy review; discard clones made before then and clone again.

---

## Frequently asked questions

<details>
<summary><strong>Does this only work on a Lenovo SR950?</strong></summary>

No. The SR950 (4× Xeon Gold 6242, DDR4-2400) is simply the reference host used to measure and validate the stack. The `CPU-NUMA` tensor-parallel backend, `x16` AVX-512 VNNI kernels, sparse flash attention, and parameterized launchers work on any multi-socket Linux x86-64 server with AVX-512 VNNI (2-, 4-, or 8-socket Intel Xeon Cascade Lake-SP through Granite Rapids, or AMD EPYC Genoa/Turin). The engine has already been [independently reproduced on a two-socket Xeon Silver machine](docs/independent-verification.md).

</details>

<details>
<summary><strong>Where does CPU inference still honestly lose to GPUs?</strong></summary>

1. **Cold long-context prefill:** even after 1.7×–2.4× prefill acceleration (`40–180 tok/s` depending on model), ingesting a brand-new 100K-token prompt takes minutes on CPU versus seconds on GPUs. Prompt caching hides this across multi-turn chats and coding-agent loops (`98.7%` KV reuse), not first-turn bulk document ingestion.
2. **High-concurrency batch serving:** GPUs win easily when serving dozens of simultaneous independent users.
3. **Open prose with low speculative acceptance:** coding, tool calling, and structured math get large speculative multipliers (`25–40 tok/s`), while high-entropy creative prose stays closer to the raw memory-bandwidth floor.

</details>

<details>
<summary><strong>Can I use LoRA adapters with multi-socket tensor parallelism?</strong></summary>

Yes. Hyper v14.5 implements **Zero-AllReduce META TP LoRA linear delay** for low-rank (`r <= 64`) adapters under `--split-mode tensor`, keeping the exact same AllReduce count as base inference (`< 1 ms` overhead). Pass `LORA_SPEC=/path/to/adapter.gguf:1.0` or preload multiple adapters at scale `0.0` with `LORA_INIT_WITHOUT_APPLY=1` for instant per-request hot-swapping.

</details>

<details>
<summary><strong>Why are rejected and refuted experiments kept in the repository?</strong></summary>

Because CPU inference tuning is full of tempting microbenchmark wins that silently break model quality or real-world throughput: e.g., lossy `NF3` on routed DeepSeek experts cut forward time `92 → 80 ms` but collapsed draft acceptance `59.7% → 50.8%`; naive linear top-k broke tie handling on `-inf` masks and hurt net tok/s `7–17%`; aggressive KDA MoE pooling (`8/12` or `16/24 anc=1`) degraded prose or timed out on code. Keeping negative controls visible prevents others from repeating dead ends.

</details>

<details>
<summary><strong>Why does <code>tools/check_gguf.py</code> refuse <code>MXFP8</code> <code>--ple</code> Engram files?</strong></summary>

In upstream `llama.cpp` `b13005`, ggml tensor type `43` is assigned to `F8_E4M3`, which collides with external `MXFP8` `--ple` Engram exports and causes load errors or corrupted embeddings. Use `Q5_K`, `Q6_K`, or `IQ4_NL` `--ple` Engram files instead.

</details>

---

## Inside the repository

```mermaid
flowchart LR
    U[Upstream llama.cpp pinned bases] --> P[Unified & feature patches]
    P --> N[Multi-socket NUMA TP + AVX-512 VNNI kernels]
    N --> S[Sparse attention, 10x indexer & multi-beam trees]
    S --> V[Bit-exact unit checks, depth curves & IMC counters]
    V --> R[Parameterized profiles, deployment guides & archive]
```

| Directory | Contents |
| --- | --- |
| [patches/](patches/README.md) | Pinned `llama.cpp` patches (including [`llama.cpp-b13005-sr950-hyper-v15.3.patch`](patches/llama.cpp-b13005-sr950-hyper-v15.3.patch) and standalone [`upstream-pr-meta-tp-zero-allreduce-lora.patch`](patches/upstream-pr-meta-tp-zero-allreduce-lora.patch)), SHA-256 checksums, porting notes, and upstream attribution |
| [profiles/](profiles/README.md) | Parameterized shell & JSON launchers for 2-socket, 4-socket, and arbitrary-socket Linux hosts |
| [docs/](docs/README.md) | Engineering case studies, [hardware sizing & deployment](docs/hardware-sizing-and-deployment.md), [env var reference](docs/environment-variables.md), [results](docs/results.md), [model guides](docs/models/README.md), and [economics](docs/case-for-cpu-multichannel.md) |
| [tools/](tools/README.md) | Repository verification, GGUF/`--ple` validation, 288-case nonzero bit-exact C++ kernel tests, context-depth curves, DRAM counter scripts, and archive search |
| [benchmarks/](benchmarks/README.md) | Dated benchmark reports, Cascade Lake VNNI microarchitecture studies, FP16 attention analysis, and refuted claims |
| [engineering/](engineering/README.md) | Dated source snapshots, complete historical engine patches, and hash-verified evidence manifests |

---

## Research principles

- **Correctness precedes speed.** Every kernel rewrite is checked bit-for-bit (`0.000e+00`) or against float64 references and validated at model level before promotion.
- **Measure at the right operating point.** Short-prompt `llama-bench` hides long-context indexer/KV collapse; we measure across context depth, cold prompts, hardware IMC DRAM counters, and draft acceptance.
- **Keep the controls and failures.** Output divergence, cache artifacts, and rejected optimizations stay visible in the record.
- **Make provenance inspectable.** Every patch pins an exact upstream commit hash and distinguishes locally authored engineering from upstream model support.

This repository publishes engineering artifacts, not model weights or compiled binaries. See [Roadmap](docs/roadmap.md) for open work.

## Attribution, citation & license

Maintained by [InfoSystemic](https://github.com/InfoSystemic). Builds on `llama.cpp`, `GGML`, model publishers, and named upstream contributors; see [provenance](docs/provenance.md) and [patch attribution](patches/ATTRIBUTION.md).

If you reference these measurements, kernels, or NUMA tensor-parallel techniques in technical writing or benchmarks, see [`CITATION.cff`](CITATION.cff) or use GitHub's **Cite this repository** button.

Original project material is available under the [MIT license](LICENSE); imported material retains its own notices and model weights remain under their respective licenses. See [CONTRIBUTING.md](CONTRIBUTING.md) for the evidence expected with an optimization.
