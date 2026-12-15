# DeepSeek-V4.1-Flash (`1017` and `1214`) on SR950 Hyper v14.5

**Status (2026-12-14):** full-checkpoint CPU inference with lossless native `MXFP4` experts, `--ple` Engram (`Q5_K`), vision projector, and 4-beam Markov-tree DSpark runs on the four-socket Xeon host using [`patches/llama.cpp-b13005-sr950-hyper-v14.5.patch`](../../patches/llama.cpp-b13005-sr950-hyper-v14.5.patch). This supersedes the earlier September 2026 short-context native prototype recorded in [DeepSeek-V4.1-Flash (historical)](deepseek-v41.md).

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

## Measured results on `DeepSeek-V4.1-Flash-1214` (Hyper v14.4 → v14.5)

Measured live on Hyper v14.4 (`6a893d6`, lossless `MXFP4` experts, `Q5_K` `--ple`, `F16` KV cache, exact `tree_margin=1.0` DSpark):

| Workload / context depth | Measured speed | Notes |
| --- | ---: | --- |
| Prefill (`2K` / `8K` / `9.2K` prompt) | **179.2 / 166.4 / 162.3 tok/s** | Single-stream, `ubatch = 1024` |
| Prefill (`28.5K` context) | **121.9 tok/s** | Multi-turn KV reuse verified (`98.7%` hit rate) |
| Sustained code generation | **36.04 tok/s** | `71.6%` DSpark acceptance |
| Parallel tool calling (2 calls in 1 turn) | **36.52 tok/s** | `73.7%` DSpark acceptance |
| Decode at `9.5K` context | **32.70 tok/s** | Sparse DSA + `two_seg` `FA_GQA` |
| Peak agentic decode | **40.37 tok/s** | `79.7%` acceptance (`mean len = 5.06`) |

**Hyper v14.5 additions (`939c062`):**
- L1-prepacked zero-spill `MXFP4_x16` and `Q8_0_x16` up to `NR = 12` (`gemm_wmax2 = 12`, `2.0×–2.4×` fewer prefill DRAM weight loads; **144/144** unit tests bit-exact `0.000e+00` via [`tools/test_hyper_v145_x16.cpp`](../../tools/test_hyper_v145_x16.cpp); single-core 3-run median 24-token prefill microbenchmark gains including pack cost: **+21.1%** on DSV4.1 `gate/up`, **+44.0%** on DSV4.1 `down`).
- `BF16 → NF4-prepk` fix for DSpark `fc.weight` (`150 MiB → 40 MiB`) and `joint_proj.weight`.
- 4-beam strictly exact (`tree_margin=1.0`) DSpark default in [`profiles/launch-deepseek-v41-flash-1214.sh`](../../profiles/launch-deepseek-v41-flash-1214.sh).

## Running it

Build `llama-server` from `b13005` + [`patches/llama.cpp-b13005-sr950-hyper-v14.5.patch`](../../patches/llama.cpp-b13005-sr950-hyper-v14.5.patch) (see [`patches/README.md`](../../patches/README.md#sr950-hyper-v145-llamacpp-b13005-sr950-hyper-v145patch)), validate files with `--check`, and launch via [`profiles/launch-deepseek-v41-flash-1214.sh`](../../profiles/launch-deepseek-v41-flash-1214.sh).

## Limits

- Live full-service end-to-end A/B timing of v14.5 over v14.4 on `1214` has not yet been re-recorded on a quiet machine; v14.5's gains above are established by the 144-case bit-exactness test and isolated single-core prefill microbenchmarks.
- Using a `1017` DSpark draft model against the `1214` target hurts acceptance; always match the drafter checkpoint revision to the target.
- Optional low-rank LoRA adapters (`LORA_SPEC=/path/to/adapter.gguf:1.0`) execute with zero extra AllReduces via META TP linear delay, provided rank `r <= 64`.
