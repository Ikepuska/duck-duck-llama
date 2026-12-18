# Reproducing the work

There are three different reproduction tasks: verify the published artifacts, reconstruct a particular implementation, and repeat its model experiment. Start at the level you need.

## 1. Verify the repository

On Linux with Python 3.12 and Bash:

```bash
python3 tools/check_repository.py
python3 tools/search_archive.py "qwen get-rows" --limit 10
```

The repository check covers both dated inventories, references to unchanged prior artifacts, source/patch hashes, Python and shell syntax, curated documentation links, the generated catalog, and the portable probe/controller tests. No model weights, inference process, network request, or privileged hardware access is required.

The same scope runs in [GitHub Actions](../.github/workflows/verify.yml). The CPU-specific and model-level checks below are separate from that CI result.

## 2. Reconstruct the right source tree

### Current flagship line: SR950 Hyper v15.5 (`llama.cpp` `b13005`, single patch)

For DeepSeek-V4.1-Flash (`748B-A16B`, `1017` / `1214`, up to **`256K` native lossless `f16` KV**), `Kimi-K3.1-Pro-General` (`1.76T` expert-pruned derivative of Moonshot's `2.8T` checkpoint, retaining full `~104–105B` active/token), and Qwen4-35B-A3B on any 2-, 4-, or 8-socket Linux AVX-512 VNNI host, reconstruct the engine directly from upstream `ggml-org/llama.cpp` tag `b13005` (`0a069810e605f3d5486bfea489164dba46647614`) with a single patch:

```bash
PROJECT_ROOT="$PWD"
git clone https://github.com/ggml-org/llama.cpp.git /path/to/llama-hyper-work
git -C /path/to/llama-hyper-work checkout --detach 0a069810e605f3d5486bfea489164dba46647614
git -C /path/to/llama-hyper-work apply --check "$PROJECT_ROOT/patches/llama.cpp-b13005-sr950-hyper-v15.5.patch"
git -C /path/to/llama-hyper-work apply "$PROJECT_ROOT/patches/llama.cpp-b13005-sr950-hyper-v15.5.patch"

cmake -S /path/to/llama-hyper-work -B /path/to/llama-hyper-work/build-hyper \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_OPENMP=OFF \
  -DGGML_AVX512_VNNI=ON \
  -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_SERVER=ON
cmake --build /path/to/llama-hyper-work/build-hyper -j --target llama-server
```

Verify the Hyper v15.5 bit-exact prefill/fusion suite, Hyper v15.4 fused MoE-down suite, Hyper v15.2–v15.3 suite, Hyper v15.1 kernel/fusion suite, v15.0 sparse prefill & 4-socket indexer, and v14.5–v14.9 `x16` / META TP LoRA paths with [`tools/test_hyper_v155_kernels.cpp`](../tools/test_hyper_v155_kernels.cpp) (`10/10` bit-exact cases, `ggml_cpu_init()`, nonzero & finite asserts), [`tools/test_hyper_v154_moe_down.cpp`](../tools/test_hyper_v154_moe_down.cpp) (`7/7` cases), [`tools/test_hyper_v153_kernels.cpp`](../tools/test_hyper_v153_kernels.cpp) (`13/13` cases), [`tools/test_hyper_v151_kernels.cpp`](../tools/test_hyper_v151_kernels.cpp) (`25/25` cases), [`tools/test_hyper_v150_sparse_prefill.cpp`](../tools/test_hyper_v150_sparse_prefill.cpp), [`tools/test_hyper_v150_meta_indexer.cpp`](../tools/test_hyper_v150_meta_indexer.cpp), [`tools/test_hyper_v149_x16.cpp`](../tools/test_hyper_v149_x16.cpp), [`tools/test_hyper_v149_meta_lora.cpp`](../tools/test_hyper_v149_meta_lora.cpp), and [`tools/test_hyper_v145_x16.cpp`](../tools/test_hyper_v145_x16.cpp). Configure `DEVICES`, `TENSOR_SPLIT`, and `THREADS` for your server using [hardware sizing & deployment](hardware-sizing-and-deployment.md) and [`profiles/`](../profiles/README.md).

### Historical September 2026 source bundles

The [latest bundle inventory](../engineering/2026-09-12/source-bundles.json) records public repositories, exact base commits, patch hashes, changed-source hashes, and reconstructed tree IDs. Each complete patch describes an alternative engine tree. Pick one model/source line; do not stack complete patches for different trees.

For example, the isolated DeepSeek port's source can be reconstructed with:

```bash
PROJECT_ROOT="$PWD"
git clone https://github.com/JigSawPT/llama.cpp.git /path/to/llama-deepseek-work
git -C /path/to/llama-deepseek-work checkout --detach 3b6fcfe4f7e2c282076f0c159278d3acfa3ad4e5
git -C /path/to/llama-deepseek-work apply --check "$PROJECT_ROOT/engineering/2026-09-12/patches/llama.cpp-deepseek41-jigsaw-0912.patch"
git -C /path/to/llama-deepseek-work apply "$PROJECT_ROOT/engineering/2026-09-12/patches/llama.cpp-deepseek41-jigsaw-0912.patch"
```

**Each bundle names its own upstream, and they are not all the same repository.** The bases live in four: `ggml-org/llama.cpp`
for the upstream lines, `unslothai/llama.cpp` for the GLM-5.3-Flash (`glm5next`) support line, `YanissAmz/llama.cpp` for the
DSpark lines, and `JigSawPT/llama.cpp` for the isolated DeepSeek port. Resolving every `base_commit` inside a single clone fails
with `fatal: reference is not a tree` for all the bundles that belong to a different upstream. Print the map first:

```bash
python3 - <<'EOF'
import json
for e in json.load(open('engineering/2026-09-12/source-bundles.json')):
    print(f"{e['name']:34s} {e['base_commit'][:12]}  {(e.get('public_remotes') or ['-'])[0]}")
EOF
```

GLM-5.3-Flash is the `llama.cpp-glm5n-goal-0904` bundle, based on `unslothai/llama.cpp`. A base commit can be fetched directly,
so no full clone is needed:

```bash
PROJECT_ROOT="$PWD"
mkdir /path/to/llama-glm5n-work && git -C /path/to/llama-glm5n-work init -q .
git -C /path/to/llama-glm5n-work fetch --depth 1 https://github.com/unslothai/llama.cpp.git \
  2e0e57f1008053bae4902a772da85e3eb99d4aff
git -C /path/to/llama-glm5n-work checkout -q FETCH_HEAD
git -C /path/to/llama-glm5n-work apply "$PROJECT_ROOT/engineering/2026-09-12/patches/llama.cpp-glm5n-goal-0904.patch"
```

Confirm the result rather than trusting the patch: `git add -A && git write-tree` must print the bundle's `git_tree`, which for
this one is `7554e6edca88f4df967d66635f2f90be6170c87e`. That check is what `reconstructed_tree_identical` records.

Use a new checkout for this example. Its [build evidence](../engineering/2026-09-12/archive/serving/fleet-0912/upstream/build-result.json) records the host configuration. It is a build-reproduction example, not a validated full-checkpoint serving recipe.

Some measured GLM/Qwen runtimes also used separately rebuilt private libraries. Their parent source, overlays, link recipes, and binary identities are archived. A base engine patch alone does not reproduce all selected libraries. Use the [September 8 layer order](../engineering/2026-09-08/README.md#source-bundles-and-reconstruction) or the later model-specific [Flash](../engineering/2026-09-12/archive/serving/fleet-0912/glmflash/README.md), [Qwen](../engineering/2026-09-12/archive/serving/fleet-0912/qwen/README.md), and [Full](../engineering/2026-09-12/archive/serving/fleet-0912/glmfull-split/README.md) recipes.

## 3. Preview a profile

The parameterized profiles render a quoted command without executing it:

```bash
python3 tools/render_profile.py profiles/20260908/qwen-flash-next-q6-mtp4.json \
  --set SERVER=/path/to/llama-server \
  --set MODEL=/path/to/qwen-shard-00001-of-000NN.gguf \
  --set DRAFT=/path/to/qwen-mtp.gguf \
  --set LIBRARY_PATH=/path/to/matching/runtime/libraries
```

The newer foreground launchers add asset, port, and library checks. They are host recipes and retain `/home/user/InfoSystemic/AI-Server`, `/models`, and `/dev/shm` paths. Archived scripts that derive sibling engine paths expect the original AI-Server directory layout. Restore/adapt that layout before invoking their build commands; the publication archive is not a drop-in installation tree.

Model shards, drafts, chat templates, runtime libraries, and NUMA topology must match the experiment. The RAM-backed Flash payload and Full hybrid draft require restaging after reboot. A missing or incompatible artifact should fail preflight before a server is started.

## 4. Repeat a model experiment

Read the model guide and original report first. Preserve the recorded source stack, precision, prompts, token budget, cache policy, and worker settings. Check output quality independently from throughput. Record actual loaded libraries and process identity, and compare against fresh controls.

Use the [tool guide](../tools/README.md) for probes and the [A/B/A controller](../engineering/2026-09-12/archive/serving/fleet-0912/AB-PROFILES.md) for the newest Flash/Qwen recipes. Its full-model comparisons require sufficient exclusive memory and free ports. Observation expiry does not mean the model process stopped.

Component fixtures that depend on Torch, official model files, CPU instruction sets, or host build products list those requirements beside their source. Their recorded results remain evidence at that scope. [Measurement methodology](methodology.md).
