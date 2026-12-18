# Tools

The tools are grouped by the evidence they produce. Repository verification is portable; model probes need a compatible running server; hardware/kernel diagnostics need the relevant CPU and build environment.

## Explore and verify

```bash
python3 tools/check_repository.py
python3 tools/search_archive.py engram --kind notes --limit 10
python3 tools/search_archive.py "qwen get-rows" --kind evidence --limit 10
```

| Tool | Purpose |
| --- | --- |
| [check_repository.py](check_repository.py) | Run publication-integrity, documentation, catalog, syntax, and portable regression checks |
| [verify_engineering_snapshot.py](verify_engineering_snapshot.py) | Check one dated snapshot's inventory, inherited references, and patch hashes |
| [search_archive.py](search_archive.py) | Search the generated artifact catalog by path and kind |
| [build_catalog.py](build_catalog.py) | Regenerate or check the catalog from the published manifests |
| [export_tuning_snapshot.py](export_tuning_snapshot.py) | Host-side source/evidence exporter; uses the documented selection/filtering policy |

Catalog searches cover the latest published version of each logical archive path and the dated engine patches. Earlier versions remain in their snapshots and Git history.

## Probe an existing model server

```bash
python3 tools/quality_probe.py --host 127.0.0.1 --port 8080 --model YOUR_MODEL_ALIAS
python3 tools/decode_bench.py --host 127.0.0.1 --port 8080 \
  --model YOUR_MODEL_ALIAS --label baseline --workloads prose,code --reps 2 \
  --out /tmp/decode-baseline.json
```

[paseo_codex_bench.py](paseo_codex_bench.py) measures what an agent gets: it drives the installed Paseo Codex wrapper as an app-server, sends one fixed no-tools turn, and reads decode, prefill and speculation counters from the server's `/metrics`. `--greedy --warm` gives fixed-output comparisons; without them the request is exactly what Codex sends, which carries no sampling fields.

[quality_probe.py](quality_probe.py) runs a small semantic smoke test. [decode_bench.py](decode_bench.py) records server decode timings, output hashes, finish information, and speculative metrics where available. These are basic probes; the compact answer validators are not a broad quality suite. Inspect failures and response completion rather than treating an aggregate timing alone as a passing result.

The newer [exact-process benchmark](../engineering/2026-09-12/archive/serving/fleet-0912/benchmark_live.py) and [A/B/A controller](../engineering/2026-09-12/archive/serving/fleet-0912/AB-PROFILES.md) add ownership, prompt-cache, completion-length, and comparison gates. Those recipes have their own host/runtime requirements.

## Inspect profiles and hardware behavior

| Tool | Scope |
| --- | --- |
| [render_profile.py](render_profile.py) | Render a parameterized profile without launching it; see [reproduction](../docs/reproducing.md#3-preview-a-profile) |
| [membw.c](membw.c) | AVX-512/OpenMP read-bandwidth diagnostic; build and placement examples are in its header |
| [barrier.c](barrier.c) | OpenMP barrier latency across thread counts and socket spans |
| [kbench.cpp](kbench.cpp), [kbench_id.cpp](kbench_id.cpp) | Dense and routed-expert component harnesses; preserve equal-work comparisons |
| [concurrent_bench.py](concurrent_bench.py) | Earlier concurrent-serving experiment harness |
| [gguf_types.py](gguf_types.py) | Historical header/type estimator; type tables and repack assumptions are revision-specific |
| [active_bytes.py](active_bytes.py) | Active bytes a forward pass streams, split shared / head / gathered / expert. Reconstructs the model size from the tensor table and prints it against the on-disk size, so a wrong block size is caught instead of silently corrupting the answer. Unknown ggml type ids raise rather than defaulting. Also models the speculative verify, where the shared weights are read once for all drafted tokens and the experts for their union |
| [check_gguf.py](check_gguf.py) | Pre-launch GGUF metadata validator using the target engine's `libggml-base.so` (zero tensor reads): checks shard completeness, split headers, truncation, `--ple` single-tensor structure, and refuses `MXFP8` `--ple` files whose ggml type 43 collides with `F8_E4M3` in upstream llama.cpp |
| [test_hyper_v155_kernels.cpp](test_hyper_v155_kernels.cpp) | 10-case Hyper v15.5 bit-exact (`bdiff = 0`) silicon verification + microbenchmark suite (`ggml_cpu_init()`, `poll=100`, `fork()` ON-vs-OFF isolation, nonzero & finite asserts) verifying 16-wide AVX-512 512-bucket CompressStore + 8-bit fine radix prefill `TOP_K` (`3.66×–5.50×` on 15 cores, `3.00×` vs v15.4), overlap-guarded fused `{MUL_MAT, PERMUTE(0,2,1,3), CONT}` (`attn_output_a`, `1.20×` prefill, `1.01×–1.03×` decode), and adaptive L2-optimal dense prefill row chunking (`1.05×–1.09×` on `attn_q_b`, `attn_output_b`, `ffn_down_shexp`, `1.01×` on `attn_q_a`) |
| [test_hyper_v154_moe_down.cpp](test_hyper_v154_moe_down.cpp) | 7-case Hyper v15.4 silicon verification + microbenchmark suite (`ggml_cpu_init()`, `poll=100`, `fork()` ON-vs-OFF isolation, nonzero & finite asserts) verifying fused `MUL_MAT_ID(ffn_down_exps) + CUSTOM(moe_weighted_sum / ffn_moe_out)` with once-per-expert parallel `MXFP4` `ypk` packing + L2-resident accumulators + in-register AVX-512 weighted FMA (`1.16×–1.23×` bit-exact on `nt=5` verify, `1.20×–1.22×` on `nt=1024` prefill, plus `Q6_K`, `Q2_K`, pruned `-1`, `w==0.0f`, 2D/3D weight, and all-masked edge cases) |
| [test_hyper_v153_kernels.cpp](test_hyper_v153_kernels.cpp) | 13-case Hyper v15.2 + v15.3 silicon verification + microbenchmark suite (`ggml_cpu_init()`, `poll=100`, `fork()` ON-vs-OFF isolation, nonzero & finite asserts) verifying K-outer L2-tiled `LIGHTNING_INDEXER` prefill (F16/F32, causal & non-causal), 16-head AVX-512 `two_seg_idx` sparse prefill `FA_GQA` (`1.35×–1.36×` on 15 cores, `max_abs <= 3.35e-8`), `two_seg` decode sanity, and flat contiguous 3D / 4×-unrolled AVX-512 / K-split `RMS_NORM` (`max_err = 0.00e+00`) |
| [test_hyper_v151_kernels.cpp](test_hyper_v151_kernels.cpp) | Comprehensive 25-case Hyper v15.1 silicon verification + microbenchmark suite (`ggml_cpu_init()`, `poll=100`, `fork()` ON-vs-OFF isolation, nonzero & finite asserts) verifying `ROPE`/`ROPE_BACK`, `DSV4_HC_POST` (decode & non-temporal prefill), unified fused `RMS_NORM+W_T hc_f16` (decode & prefill), 16-row-interleaved `ROUTER_BF16_X16` (decode & `32×8` prefill SGEMM), 15-thread `POOL_1D` (66K/256K), group-parallel striped radix `TOP_K` (66K/256K/prefill), fused low-rank LoRA (`r=1/2/4`), and split-gate/up + 2D prefill `x16` load balancing |
| [test_hyper_v150_sparse_prefill.cpp](test_hyper_v150_sparse_prefill.cpp) | 15-core NUMA-0 verification + benchmark for Hyper v15.0 zero-copy indexed two-segment sparse prefill `FA_GQA` (`4.35×–4.64×` at 16K–32K, `max_diff <= 3.17e-8`) |
| [test_hyper_v150_meta_indexer.cpp](test_hyper_v150_meta_indexer.cpp) | 4-socket `CPU-NUMA0..3` verification + benchmark for Hyper v15.0 head-sharded `LIGHTNING_INDEXER` + cached FP16 candidate-block pre-mask (`4.07×` 32K decode, `2.47×` 32K chunked prefill, `0` mask mismatches) |
| [test_meta_tp_lora.cpp](test_meta_tp_lora.cpp) | Standalone 2-device META backend regression test for [`patches/upstream-pr-meta-tp-zero-allreduce-lora.patch`](../patches/upstream-pr-meta-tp-zero-allreduce-lora.patch): verifies single-branch (`max_diff = 1.79e-7`) and chained 2-branch (`max_diff = 2.38e-7`) `AXIS_0` LoRA linear delay collapsing into 1 AllReduce |
| [test_hyper_v147_x16.cpp](test_hyper_v147_x16.cpp) | Bit-exactness regression check (`137,280/137,280` nonzero values asserted `max_abs > 1e-3f` and `max_diff == 0.0f` after `ggml_cpu_init()`) covering Hyper v14.7 once-per-op `Q8_0`/`MXFP4` dense `prepk` kernels and shared-`ypk` dual `gate+up` GEMM across all 7 `x16` formats (`MXFP4`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `NR = 1..12`, including Kimi `K=7168`) |
| [test_hyper_v146_x16.cpp](test_hyper_v146_x16.cpp) | Bit-exactness regression check (`288` cases, `165,984/165,984` nonzero values asserted `max_abs > 1e-3f` and `max_diff == 0.0f` after `ggml_cpu_init()`) covering all five Hyper v14.6 `x16` formats (`MXFP4`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `NR = 1..12`) |
| [test_hyper_v145_x16.cpp](test_hyper_v145_x16.cpp) | Bit-exactness regression check (`144` cases, `84,864/84,864` nonzero values asserted after `ggml_cpu_init()`) for Hyper v14.5+ `MXFP4_x16` and `Q8_0_x16` multi-column kernels (`NR = 1..12`) |
| [fa_mqa_check.cpp](fa_mqa_check.cpp) | CPU flash attention on an MQA cache against a float64 reference: relative RMS error and op time. Links against any ggml build, so it reproduces the FP16 V-accumulation error on stock upstream and checks a replacement kernel in the same run |
| [topk_select_check.cpp](topk_select_check.cpp) | Selection top-k with tie fallback against `std::partial_sort` as SETS on masked scores, with timings that show where selection stops winning (~25K entries for k = 512) |
| [fa_mqa_invariance_check.cpp](fa_mqa_invariance_check.cpp) | One attention query computed alone and inside 3-query batches, compared bit for bit. A speculative verify batch is that situation; the first revision of the cell-split kernel failed it and greedy text stopped being reproducible. Stock is 3.4e-4 apart, revision 2 is identical |
| [coupled_sampling_check.cpp](coupled_sampling_check.cpp) | Is `argmax(logit + Gumbel(salt, position, token))` an exact sampler? Chi-square of pick frequencies against softmax for five distributions (fresh salt, and one salt with consecutive counters), independence of consecutive positions, and what sharing the noise buys a drafter against a greedy drafter and the 1 − TV optimum |
| [couple_fit.py](couple_fit.py) | Replays drafter settings (temperature, truncation, top-1 bias) offline against a `GGML_F18_COUPLE_LOG` of the verifier's candidates and the drafter's top-10. Works because both sides add the same counter-based noise; self-checks by reproducing every logged draft token |
| [thread_profile.py](thread_profile.py) | Host-side profile of a multi-threaded server without perf, ptrace or root: per-thread faults, user/system time, context switches, threads created, run state, wait channel and CPU placement from `/proc`. Found the thread-per-upload defect and the spinning dispatch threads of the CPU-NUMA backend |
| [topk_scan_check.cpp](topk_scan_check.cpp) | The sampler's top-k candidates by an AVX-512 threshold scan over raw logits against `std::partial_sort` over candidate structs: same values in the same order for k = 1..128 with `-inf`, NaN and tied rows; a pathological ascending row is declined |
| [bench_topk.cpp](bench_topk.cpp) | Compares std::partial_sort, std::nth_element and a parallel histogram-threshold select for sparse-attention top-k, across context lengths, reporting how many indices differ rather than a bare pass/fail — the threshold variant resolves ties inside a bucket arbitrarily and a handful of boundary differences is harmless for attention |
| [decode_vs_context.py](decode_vs_context.py) | Decode rate against CONTEXT LENGTH, reporting draft acceptance and tokens-per-cycle alongside tok/s — without those two, a throughput drop cannot be told apart from speculation failing. Warms the slot first (a cold first point reads lower than a longer one) and uses `ignore_eos` with a non-repeating filler (a repetitive prompt makes the model stop after one token, which silently returned 0.00 for this measurement's entire prior life) |
| [optrace.py](optrace.py) | Parses `CPU_OP_PROFILE` lines from a server log into a per-graph, per-op-family time table. Pick the graph deliberately: a speculative run emits draft graphs and verify graphs of different sizes, and a multi-socket run emits one record per socket for the *same* graph — taking "the first big graph" silently analysed a 100 ms decode graph instead of the 8 s prefill graph that was the point |
| [ctx_snapshot.sh](ctx_snapshot.sh) | Prefills a long context once and saves the slot via `/slots/{id}?action=save`. The server builds the path as `slot_save_path + filename`, a plain concatenation, so the path argument **must** end in a slash. Verifies the file on disk rather than trusting the HTTP response. Note: on this build the artefact loads correctly (237,595 tokens, 5.2 s) but a subsequent completion did **not** reuse it — saving works, prefill-skipping does not |
| [dram_per_token.py](dram_per_token.py) | Measured DRAM bytes per generated token from the uncore IMC counters, which settles bandwidth-bound vs overhead-bound. Check the PMU cpumask first: one CPU per socket means perf aggregates the whole machine |
| [depth_curve.py](depth_curve.py), [depth_trace.py](depth_trace.py), [opdiff.py](opdiff.py) | Decode and prefill against context depth in ONE append-only session (preemptible: drops its request when another slot starts), a per-op trace at a chosen depth, and the growth table between two traces. Trace the session that produced the curve: a request restored from the prompt cache has a different cell layout and showed a +51 ms artifact |
| [draft_probe.py](draft_probe.py) | Draft acceptance on five prompts from verbatim copying to open prose. Flat and low everywhere means the draft path's inputs are wrong; a steep fall is the normal shape of a working drafter |
| [spec_detail.py](spec_detail.py) | One greedy request split into verify cycles per second and tokens per cycle, with the implied bandwidth when given the bytes per cycle and the machine's measured ceiling |
| [fit_cycle.py](fit_cycle.py) | Fits `spec_detail.py` outputs at several draft lengths to `ms = A + B·f(rows)` for a mixture-of-experts target: what is read once per cycle, what one expert set costs, and the expert term's share of the memory wall. On the archived MiMo data it reproduces 99.2 + 36.83·f(rows) and 79% |

The older GGUF estimators are exploratory diagnostics, not authoritative parsers for every model or quantization. Use the model-specific metadata checks and pinned upstream readers when validating allocation or precision. Avoid using estimated active bytes times speculative tok/s as a bandwidth measurement.

## Measure distributions, not samples

```bash
./tools/rbench.sh 18083 prod 5            # repeat the 3-prompt decode bench, report median / min / max / spread
python3 tools/lctx.py 18083 prod 200 8000 32000 100000   # decode rate against CONTEXT length, not just short prompts
python3 tools/phase.py <server.log> <bench*.json>        # graph build vs allocation vs compute, against the wall per cycle
```

`rbench.sh` exists because a single run on a 4-socket host carries about 13% spread on prefill and can stall outright: one
outlying 8-slot point in this repository's own measurements produced a wrong conclusion about aggregate throughput saturating.
Quote a median and a spread. `lctx.py` exists because every decode figure here was taken at ~200 tokens of prompt, which
measures weights only; models that keep a growing KV cache on few layers degrade very differently from conventional ones.
`phase.py` parses the engine's `LLAMA_GRAPH_PHASE_ARM_FILE` output, which separates graph construction and scheduler
allocation from actual compute — the two are easily confused when a batch shape changes and forces a rebuild.
