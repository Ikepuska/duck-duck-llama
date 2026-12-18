# Runtime profiles

Profiles connect a model, quantization, source tree, runtime libraries, and launch settings. They capture measured configurations on the four-socket Xeon host; performance and memory requirements must be rechecked on another machine.

## SR950 Hyper v15.5 launchers (`b13005`)

These parameterized shell launchers target the unified [`llama.cpp-b13005-sr950-hyper-v15.5.patch`](../patches/llama.cpp-b13005-sr950-hyper-v15.5.patch) build and take all paths from environment variables (`LLAMA_SERVER`, `MODEL`, plus optional `ENGRAM`, `DRAFT`, `MMPROJ`, `LORA_SPEC`, and `SLOT_SAVE_PATH`). Default bind address is `127.0.0.1:8080`. Pass `--check` as the first argument to validate GGUF metadata with [`tools/check_gguf.py`](../tools/check_gguf.py) before starting the server.

| Launcher | Model and stack | Guide |
| --- | --- | --- |
| [`launch-deepseek-v41-flash-1214.sh`](launch-deepseek-v41-flash-1214.sh) | DeepSeek-V4.1-Flash-1214 (or 1017): native `256K` (`262,144`) lossless `f16` KV (`0.80 GiB`), lossless MXFP4 experts + Q8_0→NF4-prepk trunk, v15.4 fused `MUL_MAT_ID(down)+moe_weighted_sum`, v15.5 AVX-512 prefill `TOP_K` & fused `attn_output_a+perm+cont`, optional `--ple` Engram (`Q5_K`/`Q6_K`/`IQ4_NL`) & `--slot-save-path` NVMe KV snapshots, physically calibrated 4-beam Markov-tree DSpark (`0.20/0.22`, `tree_margin=1.0`), indexed sparse prefill + 4-socket head-sharded `LIGHTNING_INDEXER` + zero-cast F16 sparse decode gather, optional vision and fused zero-AllReduce META TP LoRA | [DeepSeek-V4.1-Flash-1214](../docs/models/deepseek-v41-flash-1214.md) |
| [`launch-kimi-k31-pro.sh`](launch-kimi-k31-pro.sh) | Kimi-K3.1-Pro-General (1.76T MoE, ~105B active): 4-socket NUMA TP (`dio`), zero-spill L1-prepacked `NF4`/`Q2_K`/`Q3_K`, 10× transposed `LIGHTNING_INDEXER`, 4.7× sparse DSA `FA_GQA`, 4-beam DSpark, optional `ENABLE_MOE_POOL=1` (`12/16` KDA pooling) and zero-AllReduce META TP LoRA | [Kimi K3.1 Pro](../docs/models/kimi-k31-pro.md) |
| [`launch-qwen4-35b-a3b.sh`](launch-qwen4-35b-a3b.sh) | Qwen4-35B-A3B: 4-socket NUMA TP, embedded MTP, optional vision projector, optional `CPU_SET` SMT co-residency pinning and zero-AllReduce META TP LoRA | [SR950 Hyper v14](../docs/case-studies/sr950-hyper-v14.md) |

## Parameterized commands

The [September 8 profile set](20260908/README.md) replaces machine paths with explicit parameters. The renderer prints a shell-quoted command without executing it.

| Profile | Configuration |
| --- | --- |
| [Qwen Flash Next Q6 / MTP4](20260908/qwen-flash-next-q6-mtp4.json) | Q6 XL target, Q8 draft, four NUMA devices, 15 workers per socket |
| [GLM Flash Q4 / MTP2](20260908/glm-flash-q4-mtp2.json) | Q4 XL target and Q8 draft; the recorded selected Flash precision |
| [GLM Flash Q8 raw](20260908/glm-flash-q8-raw.json) | Q8 target without speculation; the raw-decode experimental stack |
| [GLM Full mixed precision / MTP2](20260908/glm-full-q4-mixed-mtp2.json) | Q4-based target with load-time requantization and a hybrid draft |

```bash
python3 tools/render_profile.py profiles/20260908/qwen-flash-next-q6-mtp4.json \
  --set SERVER=/path/to/llama-server \
  --set LIBRARY_PATH=/path/to/matching/runtime/libraries \
  --set MODEL=/path/to/qwen-shard-00001-of-000NN.gguf \
  --set DRAFT=/path/to/qwen-mtp.gguf
```

Run from the repository root. Each JSON profile declares its parameters and required source layers. The default bind address is `127.0.0.1`, port `8080`. Full also requires its chat template. See [reproduction](../docs/reproducing.md) for the engine reconstruction contract.

## Later launch and rebuild recipes

The September 12 recipes preserve the original host's paths, environment, CPU affinity, and library selection. They include foreground launchers, isolated candidate builds, and dry-run preflight checks.

| Model | Recipe and evidence | Current validation boundary |
| --- | --- | --- |
| GLM Flash | [Launcher and durable unary library](../engineering/2026-09-12/archive/serving/fleet-0912/glmflash/README.md) | Build/preflight complete; fresh full-model A/B/A pending |
| Qwen Flash Next | [Launcher, unary library, and ngram/MTP arms](../engineering/2026-09-12/archive/serving/fleet-0912/qwen/README.md) | Matched baseline relink and preflight complete; fresh A/B/A pending |
| GLM Full | [Launcher and load observations](../engineering/2026-09-12/archive/serving/fleet-0912/glmfull/README.md), [isolated split candidate](../engineering/2026-09-12/archive/serving/fleet-0912/glmfull-split/README.md) | Recorded loads fail on node 3; corrected unequal split has metadata/build evidence |
| DeepSeek V4.1 | [Native runtime record](../engineering/2026-09-08/archive/serving/fleet-0903/DEEPSEEK-V41-CPU-TUNING-20260910.md), [context/cache candidate](../engineering/2026-09-12/archive/serving/fleet-0912/deepseek-context/README.md) | Short warm requests measured; extended context remains unqualified |

These recipes need the matching AI-Server directory layout and build inputs. Archived binaries and volatile RAM-backed model payloads are not included. An isolated build or a passing dry run does not establish model quality, available memory, or a throughput gain.

The [comparison controller](../engineering/2026-09-12/archive/serving/fleet-0912/AB-PROFILES.md) documents fresh-process A/B/A runs and listener ownership checks. Parameterized commands alone do not manage concurrent model residency. The [model guides](../docs/models/README.md) are the starting point for deciding which source and precision settings to investigate.

## Earlier launchers

The four shell launchers in this directory and their [original guide](legacy-README.md) are retained for historical reproduction. Some use single-node workarounds or older MTP behavior that later source variants changed. Read them with their dated benchmark reports; use the guides above to understand the subsequent engineering.

## Portable recipe

[`glm-flash-any-sockets.json`](glm-flash-any-sockets.json) renders the GLM-5.3-Flash Q4 command for any socket count.
Its defaults describe a dual-socket ten-core host; `DEVICES`, `TENSOR_SPLIT`, `THREADS` and `CTX_SIZE` are parameters,
and it sets no `LD_LIBRARY_PATH` because a freshly built engine resolves its own libraries. It is a recipe, not a
measured result — every recorded figure in this repository is four-socket.
