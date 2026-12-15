# Open engineering work

The project's goal is to push practical, verifiable CPU and hybrid CPU+GPU inference for frontier sparse MoE models on multi-socket servers. Major milestones achieved through December 2026 (including full-checkpoint DeepSeek-V4.1-Flash at 44.7–45.0 tok/s cold / 59.2 warm and 28.5K context, 1.76T expert-pruned `Kimi-K3.1-Pro-General` at 9.4–25.6 tok/s, zero-spill `Q4_K`/`Q5_K`/`Q6_K`/`MXFP4`/`Q8_0` VNNI kernels, 10× roofline `LIGHTNING_INDEXER`, 4.7× sparse DSA `FA_GQA`, and Zero-AllReduce META TP LoRA) are documented in [Recorded results](results.md) and the [SR950 Hyper v14 case study](case-studies/sr950-hyper-v14.md).

The following work remains open:

| Priority | Next decisive work | Evidence required |
| --- | --- | --- |
| Hyper v14.6 quiet-box A/B on DeepSeek-V4.1-Flash-1214 | Record fresh quiet-box end-to-end A/B timing comparing Hyper v14.6 (`MOE_TILE_BATCH` 256-row clamp + 3D `NF4-prepk` + `chunk=64` pack threshold) against v14.5 (`44.7–45.0 tok/s` cold / `177 t/s` prefill) | Identical prompts, matched acceptance/outputs, multi-rep median and spread across 2K–32K prefill and decode |
| Modern DDR5 Xeon / EPYC qualification | Benchmark the unified `b13005` Hyper v14.6 patch on 2-socket and 4-socket DDR5 servers (Sapphire/Emerald/Granite Rapids, EPYC Genoa/Turin across `NPS1`/`NPS4`) | Clean build, `test_hyper_v146_x16` nonzero bit-exactness pass, 1→N socket scaling and context-depth curves |
| Upstream-ready patches | Split self-contained pieces (`CPU-NUMA` multi-device tensor split, F32 split-KV `FA_GQA`, transposed `LIGHTNING_INDEXER`, sparse DSA compaction, Zero-AllReduce META TP LoRA, zero-row `SIGFPE` fix) into clean upstream PRs ([candidates](upstream-candidates.md)) | Upstream CI pass, bit-exactness or float64 error bounds, no regressions on single-socket/GPU builds |
| Hybrid CPU-experts + GPU-prefill serving | Pair bulk NUMA RAM for routed MoE experts with a modest 24–48 GB GPU for dense weights and cold 100K-token prefill | Measured cold 64K/128K time-to-first-token and steady-state decode vs CPU-only baseline |
| Broader quality & accuracy benchmarks | Expand beyond the 16-task DeepSeek and 11-task Kimi regression suites to larger standardized evaluations across exact vs opt-in KDA pooling modes | Repeatable task scores comparing exact routing (`ENABLE_MOE_POOL=0`) against opt-in pooling and `NF4` trunk quantization |
| High-depth & prose speculative acceptance | Improve draft acceptance on open prose and 32K–128K context depths across DSpark, DFlash, and MTP drafters | Per-workload acceptance and tokens-per-cycle curves with exact-output parity |
| Legacy September lines (GLM Full, GLM Flash, MiMo) | Unequal split trial for GLM Full node-3 loadability; exact depth persistence for GLM Flash; quiet-box re-measure for MiMo build `0922j` | Clean loads, greedy parity, and multi-rep depth curves |

Candidate code, metadata tests, and isolated microbenchmarks are intermediate steps. Promotion to production recommendations requires full-model end-to-end evidence.
