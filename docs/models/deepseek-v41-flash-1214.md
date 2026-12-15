# DeepSeek-V4.1-Flash (`1017` and `1214`) on SR950 Hyper v14.6

**Status (2026-12-14):** full-checkpoint CPU inference with lossless native `MXFP4` experts, `--ple` Engram (`Q5_K`), vision projector, and 4-beam Markov-tree DSpark runs on the four-socket Xeon host using [`patches/llama.cpp-b13005-sr950-hyper-v14.6.patch`](../../patches/llama.cpp-b13005-sr950-hyper-v14.6.patch). This supersedes the earlier September 2026 short-context native prototype recorded in [DeepSeek-V4.1-Flash (historical)](deepseek-v41.md).

## Model stack and memory layout

Measured checkpoint stack (`DeepSeek-V4.1-Flash-1214`, GGUF-verified `748.49B` total parameters = `551.88B` trunk + MoE experts + `196.61B` Engram table, `16B` active; ~412 GiB on disk, ~398 GiB resident including KV cache and co-resident small model headroom on 755 GiB RAM):

- **Main GGUF:** `UD-Q4_K_XL` (277.5 GiB) — keeps routed MoE experts in lossless native `MXFP4` (`GGML_CPU_NF_EXPS=0`) and trunk/attention in `Q8_0` (repacked to Hadamard-256 `NF4-prepk` at load via `GGML_CPU_NF_TRUNK=nf4`, `GGML_CPU_NF_OUTPUT=nf4`).
- **Engram per-layer embeddings (`--ple`):** `Q5_K` (125.9 GiB). **Important:** do not use `MXFP8` `--ple` files with upstream `llama.cpp` `b13005` — ggml type 43 collides with `F8_E4M3` and fails or corrupts lookup; use `Q5_K`, `Q6_K`, or `IQ4_NL`. [`tools/check_gguf.py`](../../tools/check_gguf.py) checks for and refuses this mismatch before launch.
- **Speculative drafter:** matching `dspark-DeepSeek-V4.1-Flash-1214` (`Q8_0` or `BF16`, 7.9 GiB). Hyper v14.5 repacks `BF16` `fc.weight` (150 MiB → 40 MiB) and `joint_proj.weight` to `NF4-prepk` on load while keeping `markov_w1.weight` un-repacked for `ggml_get_rows`.
- **Vision projector:** `mmproj-BF16.gguf` (0.91 GiB).
- **NUMA balance:** balanced across all four sockets (`88.5 / 95.0 / 87.0 / 89.4 GiB` per node on the 755 GiB host, leaving ~357 GiB free).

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

## Running it

Build `llama-server` from `b13005` + [`patches/llama.cpp-b13005-sr950-hyper-v14.6.patch`](../../patches/llama.cpp-b13005-sr950-hyper-v14.6.patch) (see [`patches/README.md`](../../patches/README.md#sr950-hyper-v146-llamacpp-b13005-sr950-hyper-v146patch)), validate files with `--check`, and launch via [`profiles/launch-deepseek-v41-flash-1214.sh`](../../profiles/launch-deepseek-v41-flash-1214.sh).

## Limits

- Live full-service quiet-box A/B timing of v14.6 over v14.5 on `1214` was deferred while live multi-turn agent sessions were active on the host; v14.6's kernel gains are established by the 288-case nonzero bit-exact test, 15-core NUMA-0 benchmarks, and live `Qwen4-35B-A3B` prefill A/B (`211.2 → 219.6 tok/s`, +4.0%).
- Independent model-quality benchmarks (e.g. Terminal-Bench / OSWorld) on the `UD-Q4_K_XL` + `NF4-prepk` trunk configuration have not yet been run; quality evidence to date is the `15/16` (`93.8%`) cold reasoning/coding suite on `1017` and lossless native `MXFP4` experts.
- Using a `1017` DSpark draft model against the `1214` target hurts acceptance; always match the drafter checkpoint revision to the target.
- Optional low-rank LoRA adapters (`LORA_SPEC=/path/to/adapter.gguf:1.0`) execute with zero extra AllReduces via META TP linear delay, provided rank `r <= 64`.
