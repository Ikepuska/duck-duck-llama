# Multi-Socket Hardware Sizing, Deployment Patterns & Troubleshooting

Although all primary benchmark figures in Duck Duck Llama were measured on an older four-socket DDR4-2400 host (4× Intel Xeon Gold 6242, 64 physical cores, 755 GiB RAM, 360–435 GB/s aggregate bandwidth, zero GPUs), **the engine architecture is hardware-agnostic across Linux NUMA systems**.

If a ~7-year-old ~$5,000 four-socket DDR4 server can serve **DeepSeek-V4.1-Flash-1214 (`748B-A16B`) at 36–40.4 tok/s** and **Kimi K3.1 Pro (`1.76T`, `~105B` active) at 9.4 exact / 15–25.6 tok/s**, the same software unlocks frontier sparse-MoE serving across a wide spectrum of multi-socket servers, modern DDR5 platforms, and hybrid CPU+GPU deployments.

---

## 1. Supported Hardware Classes & How the Stack Scales

| Hardware class | Typical specs | Memory bandwidth (aggregate) | Best-fit models & expected behavior |
| --- | --- | --- | --- |
| **2-socket DDR4 Xeon / EPYC** (homelab, SMB, edge server) | 2× Xeon Cascade Lake / Ice Lake or EPYC Milan; 256–512 GiB RAM (12–16 channels) | ~180–300 GB/s | **Qwen4-35B-A3B**, **Qwen3.8-Flash-Next**, **GLM-5.3-Flash**, and **DeepSeek-V4.1-Flash** (with 512 GiB RAM). Set `DEVICES=CPU-NUMA0,CPU-NUMA1` and `TENSOR_SPLIT=1,1`. Already [independently verified on a 2-socket Xeon Silver host](independent-verification.md). |
| **4-socket DDR4 enterprise server** (e.g. Lenovo SR950, Dell R940, HPE DL560) | 4× Xeon Cascade Lake-SP; 512 GiB–1.5 TiB RAM (24 channels) | ~360–435 GB/s (measured reference class) | Full-checkpoint **DeepSeek-V4.1-Flash-1214** (36–40.4 tok/s decode, 122–179 tok/s prefill) co-resident with **Qwen4-35B-A3B**, or standalone **1.76T Kimi K3.1 Pro** (9.4 exact / 15–25.6 tok/s) / **1.02T MiMo-V2.6-Pro** (8.8–26.9 tok/s). |
| **Modern 2-socket DDR5 Xeon / EPYC** (Sapphire/Emerald/Granite Rapids; EPYC Genoa/Turin) | 2× 32–128 cores; 512 GiB–2 TiB DDR5 (16–24 channels); native **AVX-512 VNNI** | ~600–1,000+ GB/s | Same `CPU-NUMA` + zero-spill AVX-512 VNNI + sparse-attention stack with **1.5×–2.5× higher DRAM bandwidth** and **half the cross-socket hops** (2 sockets vs 4). Ideal for 500B–1T+ sparse MoEs at high interactive rates. |
| **4-socket / 8-socket DDR5 enterprise server** | 4×–8× Xeon Sapphire/Emerald Rapids; 1–4+ TiB DDR5 (32–64 channels) | ~1,200–2,400+ GB/s | High-capacity multi-model co-residency, unquantized/higher-precision 1T+ checkpoints, and multi-slot concurrent serving. |
| **Hybrid CPU-RAM + modest GPU** | Multi-channel Xeon/EPYC holding MoE experts in NUMA RAM + 1× 24–48 GB GPU | Bulk RAM for capacity + GPU HBM for dense/prefill | Eliminates CPU's weakest operating point (cold 100K-token prefill) while preserving the ~30× cost/GiB advantage of system RAM for sparse experts ([economics analysis](case-for-cpu-multichannel.md#7-the-honest-conclusion-hybrid-not-purity)). |

> **ISA note:** The zero-spill L1-prepacked `x16` kernels target **AVX-512F + AVX-512BW + AVX-512 VNNI** (`-DGGML_AVX512_VNNI=ON`, supported on Intel Cascade Lake-SP / Ice Lake / Sapphire–Granite Rapids and AMD EPYC Zen 4 Genoa / Zen 5 Turin). Older CPUs without AVX-512 VNNI will build and run via fallback paths but will not achieve the same multi-column throughput.

---

## 2. Memory Capacity Sizing Matrix

Size CPU inference hardware by **total resident footprint** (capacity wall) and **active bytes per token** (rate wall), never by raw total parameter count alone ([active-bytes analysis](case-for-cpu-multichannel.md#2-count-active-bytes-not-parameters)).

| Available System RAM | Recommended Model Stacks (with 128K KV + OS headroom) | Notes |
| --- | --- | --- |
| **128 GiB** | **Qwen4-35B-A3B** (`UD-Q6_K_XL` + Vision + MTP) | Leaves generous headroom for 128K–256K KV cache and host RAM prompt cache. |
| **256 GiB** | **GLM-5.3-Flash** (`Q4` + MTP2, ~120 GiB) or **Qwen3.8-Flash-Next** (`UD-Q6_K_XL`, ~169 GiB) | Fits cleanly across 2 or 4 NUMA nodes (`~45–90 GiB`/node). |
| **512 GiB** | **DeepSeek-V4.1-Flash-1214** (`UD-Q4_K_XL` 277.5 GiB + `Q5_K` `--ple` Engram 125.9 GiB + DSpark 7.9 GiB + Vision 0.9 GiB ≈ **~412 GiB**) | Use `--load-mode dio` or `GGML_LOAD_EVICT_PAGECACHE=1` so Linux page cache does not double-count weights during load. |
| **755 GiB+** | **DeepSeek-V4.1-Flash-1214 + Qwen4-35B-A3B co-resident** (~430 GiB combined, ~325 GiB free) **OR** standalone **1.02T MiMo-V2.6-Pro** (~518 GiB) **OR** standalone **1.76T Kimi K3.1 Pro** (~646 GiB) | With `mbind()` strict per-node binding, check free/reclaimable memory **per NUMA node**, not just host-wide total. |

---

## 3. Adapting the Launchers to Any Socket Count

All launchers in [`profiles/`](../profiles/README.md) default to four sockets (`CPU-NUMA0..3`), but override cleanly via environment variables for 2-socket, 4-socket, or 8-socket topologies:

```bash
# Example: 2-socket server with 32 physical cores per socket (leave 1 core/socket free -> THREADS=31)
DEVICES="CPU-NUMA0,CPU-NUMA1" \
TENSOR_SPLIT="1,1" \
THREADS=31 \
LLAMA_SERVER=/path/to/build-hyper/bin/llama-server \
MODEL=/path/to/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf \
ENGRAM=/path/to/DeepSeek-V4.1-Flash-1214-engram-Q5_K.gguf_file \
DRAFT=/path/to/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
./profiles/launch-deepseek-v41-flash-1214.sh
```

**Topology checklist before benchmarking:**
1. Verify physical core count and NUMA layout with `lscpu` and `numactl --hardware`.
2. Set `THREADS` to **`physical_cores_per_socket - 1`** (not total threads across sockets!). Leaving 1 physical core free per socket prevents Linux scheduler preemption from stalling all sockets at cross-socket barriers.
3. On AMD EPYC with multiple NPS domains (`NPS4` exposes 4 NUMA nodes per socket), each NUMA node can be addressed as its own `CPU-NUMA<n>` device; sweep `THREADS` and NPS mode (`NPS1` vs `NPS4`) rather than guessing.
4. Build with **`-DGGML_OPENMP=OFF`** so the per-socket NUMA worker pools do not contend with OpenMP thread teams.

---

## 4. Real-World Use Cases Beyond Benchmark Loops

- **Zero-cloud local coding agents:** Multi-turn coding assistants repeatedly reuse 95–99% of their system prompt and repository context (`98.7%` KV reuse observed at 28.5K context on DeepSeek-V4.1-Flash-1214), turning cold prefill into a one-time cost while parallel tool calls run at **36.5 tok/s** and structured code generation runs at **25.6–40.4 tok/s**.
- **Air-gapped & regulated enterprise serving:** Legal, healthcare, defense, finance, and industrial environments often already own high-RAM multi-socket Xeon/EPYC servers in on-prem racks where GPU allocation is unavailable, restricted, or cost-prohibitive.
- **Multi-persona / multi-adapter serving via Zero-AllReduce META TP LoRA:** Preload multiple low-rank (`r <= 64`) domain LoRA adapters at scale `0.0` via `--lora-init-without-apply --lora-scaled "a.gguf:0.0,b.gguf:0.0"` and activate them per request with zero extra cross-socket AllReduces and `< 1 ms` runtime overhead.
- **Co-resident fast + frontier serving:** A 755 GiB+ host can run a fast 35B multimodal/routing model (pinned to SMT siblings via `CPU_SET`) alongside a 748B reasoning/coding model simultaneously in RAM.
- **Academic & systems evaluation labs:** Run repeatable 500B–1T+ evaluations, kernel ablation studies, and speculative-drafter experiments without renting 8×H100 cloud nodes.

---

## 5. Common Pitfalls & Troubleshooting FAQ

| Symptom / Error | Root Cause | Fix |
| --- | --- | --- |
| `llama-server` fails or produces garbage when loading a `--ple` Engram file named `*MXFP8*` | Upstream `llama.cpp` `b13005` uses ggml type `43` for `F8_E4M3`, colliding with `MXFP8` `--ple` exports. | Use **`Q5_K`**, **`Q6_K`**, or **`IQ4_NL`** `--ple` Engram files and run [`tools/check_gguf.py`](../tools/check_gguf.py) (or `./profiles/launch-*.sh --check`) before starting. |
| Server OOM-kills halfway through loading even though `free -h` shows plenty of total RAM | Strict `mbind()` allocates each tensor-parallel shard onto its own NUMA node; a leftover page cache or co-resident process sitting on one node exhausts that node first. | Set `GGML_LOAD_EVICT_PAGECACHE=1` and `--load-mode dio` (for checkpoints near RAM capacity), and inspect per-node free RAM with `numactl --hardware`. |
| `mbind()` fails immediately inside Docker / Kubernetes / restricted `systemd` units | Default container seccomp profiles block `mbind` / `set_mempolicy`. | Grant `CAP_SYS_NICE` / allow `mbind` in seccomp, or run outside restricted namespaces. Strict `mbind()` intentionally fails loudly rather than silently losing NUMA locality. |
| `--list-devices` does not show `CPU-NUMA0`, `CPU-NUMA1`, ... | `GGML_CPU_NUMA_DEVICES=1` is opt-in and was not exported in the shell. | Export `GGML_CPU_NUMA_DEVICES=1` before running `llama-server --list-devices` (see [`patches/PORTING.md`](../patches/PORTING.md)). |
| Multi-socket decode stutters or drops 30–50% intermittently | Setting `THREADS` equal to all physical cores per socket (or building with `-DGGML_OPENMP=ON`) causes OS/background threads to preempt a barrier participant, stalling all sockets. | Rebuild with `-DGGML_OPENMP=OFF` and set `THREADS` to `physical_cores_per_socket - 1` (e.g., `15` on 16-core sockets). |
| Low DSpark acceptance on DeepSeek-V4.1-Flash-1214 | Using the older `1017` DSpark drafter with the `1214` target checkpoint, or enabling lossy `NF3` on routed MoE experts (`GGML_CPU_NF_EXPS=nf3`). | Match the `1214` DSpark checkpoint to the `1214` target and keep `GGML_CPU_NF_EXPS=0` (lossless native `MXFP4`). |
| `SIGFPE` crash on prompts > 1024 tokens with Qwen4 | `crop_before_nextn` can emit a 0-row ubatch, triggering division by zero in earlier builds. | Included fix (`38f9af7`) in [`patches/llama.cpp-b13005-sr950-hyper-v14.5.patch`](../patches/llama.cpp-b13005-sr950-hyper-v14.5.patch). |
| Long-context decode falls off a cliff at 16K–64K | Missing sparse DSA compaction or running an unpatched `LIGHTNING_INDEXER`. | Ensure `GGML_CPU_FA_GQA=2`, `GGML_CPU_FA_GQA_VIS=1`, `GGML_CPU_FA_GQA_SPARSE=1`, and `LLAMA_DSV41_SPARSE=1` (for DeepSeek-V4.1) are exported. |
