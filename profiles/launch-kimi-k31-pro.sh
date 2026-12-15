#!/usr/bin/env bash
# Kimi K3.1 Pro (~646 GiB mixed MXFP4/Q3_K/Q2_K experts + Q6_K/Q8_0 trunk)
# on a 4-socket AVX-512 VNNI CPU host using SR950 Hyper v14.5
# (llama.cpp-b13005-sr950-hyper-v14.5.patch).
#
# Usage:
#   LLAMA_SERVER=/path/to/build-hyper/bin/llama-server \
#   MODEL=/path/to/Kimi-K3.1-Pro-00001-of-00008.gguf \
#   DRAFT=/path/to/Kimi-K3.1-Pro-DSpark-Q8_0.gguf \
#   ./profiles/launch-kimi-k31-pro.sh
#
# By default, confidence-weighted MoE speculative batch expert pooling is OFF
# for exact routing (GGML_MOE_BATCH_POOL_CTL unset) and tree_margin=1.0.
# Set ENABLE_MOE_POOL=1 to enable the measured 12/16 KDA pooling profile
# (preserves all 16 experts on global DSA layers and first/last 4 layers;
# see docs/models/kimi-k31-pro.md for accuracy and throughput trade-offs).
#
# Run with `--check` as the first argument to validate GGUF metadata before launch.
set -euo pipefail

: "${LLAMA_SERVER:?set LLAMA_SERVER to the patched llama-server binary}"
: "${MODEL:?set MODEL to the first GGUF shard}"

BIN_DIR="$(cd "$(dirname "$LLAMA_SERVER")" && pwd)"
THREADS="${THREADS:-15}"
DEVICES="${DEVICES:-CPU-NUMA0,CPU-NUMA1,CPU-NUMA2,CPU-NUMA3}"
TENSOR_SPLIT="${TENSOR_SPLIT:-1,1,1,1}"

DRAFT="${DRAFT:-}"
LORA_SPEC="${LORA_SPEC:-}"

LORA_ARGS=()
if [ -n "$LORA_SPEC" ]; then
  if [ "${LORA_INIT_WITHOUT_APPLY:-0}" = "1" ]; then
    LORA_ARGS+=(--lora-init-without-apply)
  fi
  LORA_ARGS+=(--lora-scaled "$LORA_SPEC")
fi

SPEC_ARGS=()
if [ "${DISABLE_SPEC:-0}" != "1" ]; then
  if [ -n "$DRAFT" ]; then
    SPEC_ARGS=(
      --spec-type "${SPEC_TYPE:-ngram-mod,draft-dspark}"
      --spec-ngram-mod-n-match "${NGRAM_MATCH:-16}"
      --spec-ngram-mod-n-min "${NGRAM_MIN:-4}"
      --spec-ngram-mod-n-max "${NGRAM_MAX:-12}"
      --spec-draft-model "$DRAFT"
      --spec-draft-device "$DEVICES"
      --spec-draft-ngl all
      --spec-draft-type-k "${DRAFT_KV_TYPE_K:-f16}"
      --spec-draft-type-v "${DRAFT_KV_TYPE_V:-f16}"
      --spec-draft-n-max "${NMAX:-11}"
      --spec-draft-p-min "${PMIN:-0.25}"
    )
  else
    SPEC_ARGS=(
      --spec-type "${SPEC_TYPE:-ngram-mod}"
      --spec-ngram-mod-n-match "${NGRAM_MATCH:-16}"
      --spec-ngram-mod-n-min "${NGRAM_MIN:-4}"
      --spec-ngram-mod-n-max "${NGRAM_MAX:-12}"
    )
  fi
fi

if [[ ${1:-} == --check ]]; then
  CHECK_ARGS=("$BIN_DIR" "$MODEL")
  [ -n "$DRAFT" ] && [ "${DISABLE_SPEC:-0}" != "1" ] && CHECK_ARGS+=("$DRAFT")
  exec python3 "$(dirname "$0")/../tools/check_gguf.py" "${CHECK_ARGS[@]}"
fi

export LD_LIBRARY_PATH="${BIN_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 4-socket NUMA tensor parallelism
export GGML_CPU_NUMA_DEVICES=1
export GGML_CPU_NUMA_THREADS="$THREADS"
export GGML_CPU_NUMA_POLL="${NUMA_POLL:-100}"
export GGML_CPU_NUMA_REPACK=1
export GGML_CPU_NUMA_FUSED_REDUCE=1
export GGML_CPU_NUMA_MERGE_REDUCE=1
export GGML_CPU_NUMA_DIRECT_ALLREDUCE=1
export GGML_CPU_NUMA_FUSED_REDUCE_SINGLE_MAX_ELEMENTS="${FUSED_REDUCE_SINGLE_MAX:-98304}"
export GGML_META_REDUCE_NT=1
export GGML_META_F18=2

# AVX-512 VNNI x16 + L1-prepacked zero-spill NF4 trunk/output/DSpark + Q8_K prepack
export GGML_CPU_X16_MXFP4=1
export GGML_CPU_X16_Q2_K=1
export GGML_CPU_X16_Q3_K=1
export GGML_CPU_X16_Q4_K=1
export GGML_CPU_X16_Q5_K=1
export GGML_CPU_X16_Q6_K=1
export GGML_CPU_X16_Q8_0=1
export GGML_CPU_X16_ATTN3D=1
export GGML_CPU_X16_GEMM=1
export GGML_CPU_X16_PREFETCH="${GGML_CPU_X16_PREFETCH:-1}"
export GGML_CPU_NF_TRUNK="${GGML_CPU_NF_TRUNK:-nf4}"
export GGML_CPU_NF_OUTPUT="${GGML_CPU_NF_OUTPUT:-nf4}"
export GGML_CPU_NF_DSPARK="${GGML_CPU_NF_DSPARK:-nf4}"
export GGML_CPU_NF_INCLUDE_Q8="${GGML_CPU_NF_INCLUDE_Q8:-1}"
export GGML_CPU_NF_EXPS="${GGML_CPU_NF_EXPS:-0}"
export GGML_CPU_NF_PREPK="${GGML_CPU_NF_PREPK:-1}"
export GGML_CPU_Q8K_PREPK="${GGML_CPU_Q8K_PREPK:-1}"
export GGML_CPU_X16_CHUNK_MAX="${GGML_CPU_X16_CHUNK_MAX:-64}"
export GGML_CPU_X16_CHUNK_MAX_BATCH=64
export GGML_CPU_X16_MOE_TILE_DECODE="${GGML_CPU_X16_MOE_TILE_DECODE:-64}"
export GGML_CPU_X16_MOE_TILE_BATCH=512
export GGML_MP_CPU_CTL=0x2007
export GGML_MP_ROUTER_BF16=1

# Sparse DSA FA_GQA + transposed AVX-512 lightning_indexer
export GGML_CPU_FA_GQA=2
export GGML_CPU_FA_GQA_VIS=1
export GGML_CPU_FA_GQA_PACKED="${GGML_CPU_FA_GQA_PACKED:-1}"
export GGML_CPU_FA_GQA_KBLOCK="${GGML_CPU_FA_GQA_KBLOCK:-1}"
export GGML_CPU_FA_GQA_FUSED="${GGML_CPU_FA_GQA_FUSED:-3}"
export GGML_CPU_FA_GQA_FUSED_MIN_KV="${GGML_CPU_FA_GQA_FUSED_MIN_KV:-64}"
export GGML_CPU_FA_GQA_SPARSE="${GGML_CPU_FA_GQA_SPARSE:-1}"
export GGML_LOAD_EVICT_PAGECACHE=1
export LLAMA_ARG_CACHE_RAM="${CACHE_RAM:-8192}"

# 4-beam Markov-tree DSpark speculation (default exact tree_margin=1.0)
export GGML_DSPARK_TREE="${GGML_DSPARK_TREE:-1}"
export GGML_DSPARK_TREE_SIZE="${GGML_DSPARK_TREE_SIZE:-12}"
export GGML_DSPARK_BEAMS="${GGML_DSPARK_BEAMS:-4}"
export GGML_DSPARK_COST_ALPHA="${GGML_DSPARK_COST_ALPHA:-0.01}"
export GGML_DSPARK_COST_ALPHA_HI="${GGML_DSPARK_COST_ALPHA_HI:-0.02}"
export GGML_DSPARK_CTL="${DSPARK_CTL:-/tmp/sr950_hyper_kimi_dspark_ctl}"
if [ ! -f "$GGML_DSPARK_CTL" ]; then
  if [ "${ENABLE_MOE_POOL:-0}" = "1" ]; then
    echo "0.01 8 0.20 8 0.02 0.80 1 0.25" > "$GGML_DSPARK_CTL"
  else
    echo "0.01 8 0.20 8 0.02 1.00 1 0.25" > "$GGML_DSPARK_CTL"
  fi
fi

# Opt-in confidence-weighted MoE-Spec collaborative batch expert pooling
if [ "${ENABLE_MOE_POOL:-0}" = "1" ]; then
  export GGML_MOE_BATCH_POOL_CTL="${MOE_POOL_CTL:-/tmp/sr950_hyper_kimi_moe_pool.cfg}"
  if [ ! -f "$GGML_MOE_BATCH_POOL_CTL" ]; then
    echo "12 16 4 0.78 0 0 0.00 16 0.00 0 16" > "$GGML_MOE_BATCH_POOL_CTL"
  fi
fi

exec "$LLAMA_SERVER" \
  -m "$MODEL" \
  --alias "${ALIAS:-kimi-k3.1-pro}" \
  --load-mode "${LOAD_MODE:-dio}" \
  --fit off \
  --device "$DEVICES" \
  --split-mode tensor \
  --tensor-split "$TENSOR_SPLIT" \
  -ngl 999 \
  -t "$THREADS" \
  --threads-batch "$THREADS" \
  -c "${CTX_SIZE:-131072}" \
  -b "${BATCH:-2048}" \
  -ub "${UBATCH:-1024}" \
  -np "${NP:-1}" \
  --flash-attn on \
  --cache-type-k "${KV_TYPE_K:-f16}" \
  --cache-type-v "${KV_TYPE_V:-f16}" \
  "${SPEC_ARGS[@]}" \
  --jinja \
  --metrics \
  --host "${HOST:-127.0.0.1}" \
  --port "${PORT:-8080}" \
  "${LORA_ARGS[@]}" \
  "$@"
