# Duck Duck Llama

**High-speed, zero-GPU CPU inference for frontier sparse MoE LLMs (up to 1T+ parameters) on multi-socket servers.**

[![Verify repository](https://github.com/InfoSystemic/duck-duck-llama/actions/workflows/verify.yml/badge.svg)](https://github.com/InfoSystemic/duck-duck-llama/actions/workflows/verify.yml)

[Quick start](#quick-start) · [Core capabilities](#core-capabilities) · [Measured results](docs/results.md) · [Case studies](docs/README.md#engineering-case-studies) · [Model guides](docs/models/README.md) · [Reproduce](docs/reproducing.md)

---

## Why this project exists

Modern frontier open-weight models — **DeepSeek-V4.1-Flash (552B)**, **Kimi K3.1 Pro (1T)**, **MiMo-V2.6-Pro (1.02T)**, **GLM-5.3**, and **Qwen4** — are sparse **Mixture-of-Experts (MoE)** architectures. They require **200–700+ GiB** of memory just to load, yet activate only a small fraction of their parameters per token.

That creates a structural asymmetry:

- **Memory capacity is the first wall.** Holding a 500B–1T checkpoint in GPU VRAM takes 8–16+ flagship cards ($40k–$110k+ in silicon). Multi-socket Linux servers (2-, 4-, or 8-socket Xeon or EPYC hosts with 512 GiB–2 TiB of multi-channel DDR4/DDR5) solve the capacity wall at roughly **30× lower cost per GiB** ([The case for CPU + multi-channel memory](docs/case-for-cpu-multichannel.md)).
- **The remaining bottleneck is software, not just silicon.** Stock CPU inference engines cannot shard tensors across NUMA sockets, stall on cross-socket barriers and collectives, suffer AVX-512 register spills on speculative/prefill batches, re-stream KV caches unnecessarily during verification, and scan masked sparse-attention columns in $O(n_{\text{kv}})$.

**Duck Duck Llama** is an open, reproducible `llama.cpp` / GGML CPU inference engineering stack that closes that gap. It combines a multi-socket NUMA tensor-parallel runtime, bit-exact AVX-512 VNNI kernels, long-context sparse attention and indexer acceleration, multi-beam speculative decoding, parameterized launch profiles, and hardware-counter verification — turning multi-socket CPU servers into fast, interactive serving platforms for 35B–1T+ models with **zero GPUs**.

> While all primary measurements in this repository were taken on one reference four-socket host (4× Xeon Gold 6242, 64 physical cores, 755 GiB DDR4-2400, 360–435 GB/s aggregate, no GPU), the NUMA tensor-parallel backend, kernels, and parameterized launchers apply broadly to **2-socket, 4-socket, and larger Linux NUMA servers** (Xeon Cascade Lake-SP / Ice Lake / Sapphire–Granite Rapids and AVX-512 EPYC Genoa / Turin), multi-channel workstations, and hybrid CPU-RAM + GPU systems. The engine has already been [independently reproduced on a two-socket Xeon Silver machine](docs/independent-verification.md).

---

## Core capabilities

| Capability | What it solves | Key engineering & verified impact |
| --- | --- | --- |
| **Multi-socket NUMA tensor parallelism** | Upstream `llama.cpp` has no multi-device CPU tensor split; cross-socket traffic destroys bandwidth scaling | Per-socket `CPU-NUMA` devices with strict `mbind()` locality, pinned worker teams, 64-aligned FFN sharding, non-temporal cross-socket AllReduces, and **16× smaller `ffn_moe_out` PARTIAL AllReduces** (**3.20×** faster prefill collectives; **4.07×** 1→4 socket scaling). [NUMA case study](docs/case-studies/numa-and-bandwidth.md) · [Hyper v14](docs/case-studies/sr950-hyper-v14.md) |
| **Zero-AllReduce META TP LoRA** | Applying LoRA adapters under `--split-mode tensor` previously failed or forced extra cross-socket AllReduces per layer | Uses exact linearity $B \cdot \sum_s (A_s x_s) = \sum_s (B \cdot A_s x_s)$ to absorb low-rank (`r <= 64`) `MIRRORED` LoRA `B` projections into the `PARTIAL` stream before existing reductions: **0 extra AllReduces**, `< 1 ms` runtime overhead, and per-request hot-swap via `--lora-init-without-apply`. [Hyper v14](docs/case-studies/sr950-hyper-v14.md) |
| **Zero-spill L1-prepacked AVX-512 VNNI kernels (`NR=1..12`)** | Naive multi-column GEMMs collapse on speculative verify and prefill batches due to ZMM register spills, Port-0 `vpmulld` bottlenecks, and pointer chasing | Rewritten `x16` VNNI kernels for `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `MXFP4`, and Hadamard-256 `NF4` with L1 activation prepacking, 0 ZMM stack spills, and 4 KiB page-crossing `_MM_HINT_T1` prefetch: **+24% to +93%** `Q2_K`/`Q3_K` bandwidth, **2.0×–2.4×** fewer `MXFP4`/`Q8_0` prefill DRAM loads (**+21–44%** single-core prefill), **100% bit-exact (`0.000e+00`)**. [Quantization & layout](docs/case-studies/quantization-and-layout.md) · [Unit test](tools/test_hyper_v145_x16.cpp) |
| **On-load working-set compression (lossless experts)** | Dense trunk, output head, and drafter weights are read every verify step regardless of routing | Repacks `Q8_0`/`Q6_K`/`BF16` trunk, output, and DSpark tensors (including `BF16` `fc.weight`, 150 → 40 MiB) to Hadamard-256 `NF4-prepk` at load time while keeping routed MoE experts in native lossless `MXFP4`/`Q2_K`/`Q3_K`. |
| **Long-context sparse attention & 10× indexer** | At 12K–128K context, sparse-attention indexers and masked KV scans dominate decode and prefill | L1-resident transposed AVX-512 `LIGHTNING_INDEXER` hitting **140.6 GFLOP/s/core (99.8% FMA roofline; 10.08× prefill, 5.60× 21K decode)**; zero-allocation AVX-512BW sparse DSA `FA_GQA` column compaction (**4.70×** prefill / **4.22×** decode); zero-copy two-segment shared-raw `FA_GQA`; F32-accumulated grouped-query split-KV flash attention (**14×** verify speedup, `4e-2 → 1e-6` error). [Hyper v14](docs/case-studies/sr950-hyper-v14.md) |
| **Multi-beam speculative decoding & fused ops** | Speculative verification must amortize weight reads without corrupting recurrent/KV state or stalling on rollbacks | Zero-copy 4-beam Markov-tree DSpark with tree-KDA/GDN replay, tree-Engram hashing, and in-place `seq_rm_tree`; suffix n-gram + DSpark hybrid drafting; DFlash block-drafter and detached MTP support; coupled Gumbel-max sampling; fused AVX-512 `moe_weighted_sum` (−2,944 graph nodes), NUMA-replicated `res_predot`, and fused hyper-connections. [Speculative decoding](docs/case-studies/speculative-decoding.md) · [Block drafter](docs/case-studies/block-drafter.md) |
| **Verification, profiling & safety tooling** | Throughput claims without numerical checks or depth curves hide silent corruption and long-context regressions | Bit-exact kernel tests (`144/144` x16, `3,312/3,312` indexer, F32 attention invariance), pre-launch GGUF & `--ple` MXFP8 type-43 validator ([`check_gguf.py`](tools/check_gguf.py)), uncore DRAM bandwidth & depth-curve profilers, and retained refuted/rejected experiments. [Tools](tools/README.md) |

---

## Headline measured results

All results below are measured on the four-socket DDR4-2400 reference host (0 GPUs). Each row reflects a distinct model, quantization, workload, and precision setting; they are **not** a cross-model ranking ([methodology and scope](docs/methodology.md)).

| Model | Active / total scale | Engine & stack | Measured throughput | Evidence & limits |
| --- | --- | --- | --- | --- |
| [**DeepSeek-V4.1-Flash-1214**](docs/models/deepseek-v41-flash-1214.md) | 16B active / 552B total (~400 GiB RAM) | Hyper v14.4–v14.5 (`b13005`), lossless `MXFP4` experts, `Q5_K` `--ple` Engram, exact `tree_margin=1.0` DSpark | **36.0–40.4 tok/s** decode (code/tools/agent; **32.7** @ 9.5K); **162–179 tok/s** prefill (**121.9** @ 28.5K) | `1017` cold 16-task suite: **34.00 tok/s** mean, **15/16 (93.8%)** passed. [Guide](docs/models/deepseek-v41-flash-1214.md) |
| [**Kimi K3.1 Pro**](docs/models/kimi-k31-pro.md) | 1T total MoE (~646 GiB RAM, `dio`) | Hyper v14.3–v14.5 (`b13005`), L1-prepk `Q2_K`/`Q3_K`/`NF4`, 10× indexer, 4.7× sparse DSA `FA_GQA`, 4-beam DSpark | **15.3–15.9 tok/s** 11-task mean (**25.6** code, opt-in `12/16` KDA pool @ matched 10/11; **9.4** exact); **41.6 tok/s** `0→12K` prefill (**1.73×**, **8.0×** flatter slope) | Pooling is off by default (`ENABLE_MOE_POOL=0`) for exact routing. [Guide](docs/models/kimi-k31-pro.md) |
| [**MiMo-V2.6-Pro-RL**](docs/models/mimo-v26-pro.md) | 42B active / 1.02T total (518 GiB MXFP4/Q8_0) | 4-way NUMA TP + DFlash block drafter + split-KV `FA_GQA` + F32 vision projector | **8.8–26.9 tok/s** by workload (**16.3** code; **7.94** raw vs **1.03** single-node); **6.4 tok/s** @ 64K (was 1.98) | Vision, audio, and tool calls verified; acceptance drives prose rate. [Guide](docs/models/mimo-v26-pro.md) |
| [**GLM-5.3-Flash**](docs/models/glm-flash.md) | MoE Q4 / Q8 + MTP2 | 4-socket NUMA TP + 17 decode-series patches (blocked indexer, shared worker teams, coupled sampling) | **19.8–20.6 tok/s** @ 4K (**12.6** @ 128K); Q8 raw **239–241 GB/s** counter-measured DRAM | Independently reproduced on a 2-socket Xeon Silver host. [Guide](docs/models/glm-flash.md) · [2-socket report](docs/independent-verification.md) |
| [**Qwen3.8-Flash-Next**](docs/models/qwen-flash-next.md) & **Qwen4-35B-A3B** | Sparse MoE + MTP + Vision | NUMA TP + corrected gather + Hyper v14.5 zero-row `SIGFPE` fix + optional SMT co-residency | **21.5–24.4 prose / 28.5–31.6 code tok/s** (Qwen3.8 Q6/MTP4); Qwen4 co-resident w/ DeepSeek-V4.1 | [Qwen guide](docs/models/qwen-flash-next.md) · [Launcher](profiles/launch-qwen4-35b-a3b.sh) |

See [Recorded results](docs/results.md) for the full table including earlier [GLM-5.3 Full](docs/models/glm-full.md), [historical native DeepSeek](docs/models/deepseek-v41.md), Qwen-Image-2.1 on CPU, and component microbenchmarks.

---

## Where this applies — and honest limits

**Strong fits:**
- **Multi-socket Linux servers (2, 4, or 8 sockets)** with high memory capacity and 12–48+ aggregate DDR4/DDR5 channels (used enterprise Xeon Gold/Platinum or EPYC servers costing a fraction of multi-GPU nodes).
- **Private / air-gapped serving and local coding agents** needing 100B–1T+ models with 64K–256K context and hot-swappable LoRA adapters without cloud APIs or GPU clusters.
- **Hybrid CPU-RAM + modest GPU deployments**, where bulk MoE experts live in NUMA RAM and dense/prefill paths can offload to a smaller card.
- **Systems & kernel researchers** looking for bit-exact AVX-512 VNNI references, NUMA collective patterns, and reproducible negative results.

**Honest limits:**
- **Cold long-context prefill:** even after 1.7×–2.4× prefill acceleration (40–180 tok/s depending on model), cold 100K-token prompts take minutes on CPU vs seconds on GPUs. Prompt caching hides this across multi-turn sessions, not first-turn batch ingestion.
- **ISA & memory channels:** peak kernel speeds require **AVX-512 VNNI** (Cascade Lake-SP / Ice Lake / Sapphire–Granite Rapids / EPYC Zen 4+). Single-socket dual-channel desktops remain bounded by DRAM bandwidth.
- **Open-prose speculation:** speculative speedups depend on draft acceptance; structured coding, tool calls, and math see much larger gains than high-entropy open prose.

---

## Quick start

### 1. Build the unified SR950 Hyper v14.5 engine (`b13005`)

On a Linux host with AVX-512 VNNI (`-DGGML_OPENMP=OFF` is intentional so per-socket NUMA worker teams do not oversubscribe):

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 0a069810e605f3d5486bfea489164dba46647614
git apply --check /path/to/duck-duck-llama/patches/llama.cpp-b13005-sr950-hyper-v14.5.patch
git apply /path/to/duck-duck-llama/patches/llama.cpp-b13005-sr950-hyper-v14.5.patch

cmake -S . -B build-hyper \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_OPENMP=OFF \
  -DGGML_AVX512_VNNI=ON \
  -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_SERVER=ON
cmake --build build-hyper -j --target llama-server
```

### 2. Launch with a parameterized profile

Set `DEVICES`, `TENSOR_SPLIT`, and `THREADS` (per socket — leave 1 physical core free per socket) to match your host's NUMA topology (2, 4, or more sockets):

```bash
# Optional pre-launch GGUF + --ple metadata validation (zero tensor reads)
LLAMA_SERVER=/path/to/build-hyper/bin/llama-server \
MODEL=/path/to/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf \
ENGRAM=/path/to/DeepSeek-V4.1-Flash-1214-engram-Q5_K.gguf_file \
DRAFT=/path/to/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
./profiles/launch-deepseek-v41-flash-1214.sh --check

# Serve on 127.0.0.1:8080 (override DEVICES / TENSOR_SPLIT / THREADS for 2-socket hosts)
LLAMA_SERVER=/path/to/build-hyper/bin/llama-server \
MODEL=/path/to/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf \
ENGRAM=/path/to/DeepSeek-V4.1-Flash-1214-engram-Q5_K.gguf_file \
DRAFT=/path/to/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
./profiles/launch-deepseek-v41-flash-1214.sh
```

Ready-to-use parameterized launchers are also provided for [Kimi K3.1 Pro](profiles/launch-kimi-k31-pro.sh), [Qwen4-35B-A3B](profiles/launch-qwen4-35b-a3b.sh), and arbitrary socket counts ([`profiles/glm-flash-any-sockets.json`](profiles/glm-flash-any-sockets.json)).

### 3. Verify the repository without model weights

On Linux with Python 3.12 and Bash:

```bash
git clone https://github.com/InfoSystemic/duck-duck-llama.git
cd duck-duck-llama
python3 tools/check_repository.py
python3 tools/search_archive.py engram --kind notes --limit 10
```

`check_repository.py` validates snapshot SHA-256 manifests, catalog integrity, Python syntax, all curated local links, and portable regression tests without starting a model. See [reproduction](docs/reproducing.md) for full engine reconstruction and kernel unit tests (such as [`tools/test_hyper_v145_x16.cpp`](tools/test_hyper_v145_x16.cpp)).

> Note: the repository's history was rewritten on 2026-09-24 as part of a privacy review; discard clones made before then and clone again.

---

## Inside the repository

```mermaid
flowchart LR
    U[Upstream llama.cpp pinned bases] --> P[Unified & feature patches]
    P --> N[Multi-socket NUMA TP + AVX-512 VNNI kernels]
    N --> S[Sparse attention, indexer & multi-beam speculation]
    S --> V[Bit-exact unit checks, depth curves & IMC counters]
    V --> R[Parameterized profiles, case studies & archive]
```

| Directory | Contents |
| --- | --- |
| [patches/](patches/README.md) | Pinned `llama.cpp` patches (starting with [`llama.cpp-b13005-sr950-hyper-v14.5.patch`](patches/llama.cpp-b13005-sr950-hyper-v14.5.patch)), SHA-256 checksums, porting notes, and upstream attribution |
| [profiles/](profiles/README.md) | Parameterized shell/JSON launchers for 2- and 4-socket hosts plus historical host-specific recipes |
| [docs/](docs/README.md) | Engineering case studies, measured results, methodology, model guides, and the multi-channel CPU economics analysis |
| [tools/](tools/README.md) | Repository verification, GGUF/`--ple` validation, bit-exact C++ kernel tests, context-depth curves, DRAM counter scripts, and archive search |
| [benchmarks/](benchmarks/README.md) | Dated benchmark reports, microarchitecture studies (VNNI broadcast, FP16 attention accumulation), and refuted claims |
| [engineering/](engineering/README.md) | Dated source snapshots, complete historical engine patches, and hash-verified evidence manifests |

---

## Research principles

- **Correctness precedes speed.** Every kernel rewrite is checked bit-for-bit or against float64 references and validated at model level before promotion.
- **Measure at the right operating point.** Short-prompt `llama-bench` hides long-context indexer/KV collapse; we measure across context depth, cold prompts, hardware DRAM counters, and draft acceptance.
- **Keep the controls and failures.** Output divergence, cache artifacts, and rejected optimizations (`NF3` experts, aggressive MoE pooling, broken linear top-k tie-breaking) stay documented alongside the wins.
- **Make provenance inspectable.** Every patch pins an exact upstream commit hash and distinguishes locally authored engineering from upstream model support.

This repository publishes engineering artifacts, not model weights or compiled binaries. See [Roadmap](docs/roadmap.md) for open work.

## Attribution and license

Maintained by [InfoSystemic](https://github.com/InfoSystemic). Builds on `llama.cpp`, `GGML`, model publishers, and named upstream contributors; see [provenance](docs/provenance.md) and [patch attribution](patches/ATTRIBUTION.md).

Original project material is available under the [MIT license](LICENSE); imported material retains its own notices and model weights remain under their respective licenses. See [CONTRIBUTING.md](CONTRIBUTING.md) for the evidence expected with an optimization.
