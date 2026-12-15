#!/usr/bin/env bash
# Qwen4-35B-A3B on a 4-socket AVX-512 VNNI CPU host using SR950 Hyper v14.5
# (llama.cpp-b13005-sr950-hyper-v14.5.patch).
#
# Supports embedded MTP speculation, optional multimodal projector (--mmproj),
# optional zero-AllReduce META TP LoRA (--lora-scaled), and optional CPU_SET
# pinning (e.g. SMT sibling range when co-resident with a larger model).
#
# Usage:
#   LLAMA_SERVER=/path/to/build-hyper/bin/llama-server \
#   MODEL=/path/to/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
#   MMPROJ=/path/to/mmproj-BF16.gguf \
#   ./profiles/launch-qwen4-35b-a3b.sh
#
# Run with `--check` as the first argument to validate GGUF metadata before launch.
set -euo pipefail

: "${LLAMA_SERVER:?set LLAMA_SERVER to the patched llama-server binary}"
: "${MODEL:?set MODEL to the first GGUF shard}"

BIN_DIR="$(cd "$(dirname "$LLAMA_SERVER")" && pwd)"
THREADS="${THREADS:-15}"
DEVICES="${DEVICES:-CPU-NUMA0,CPU-NUMA1,CPU-NUMA2,CPU-NUMA3}"
TENSOR_SPLIT="${TENSOR_SPLIT:-1,1,1,1}"

MMPROJ="${MMPROJ:-}"
LORA_SPEC="${LORA_SPEC:-}"

MMPROJ_ARGS=()
if [ -n "$MMPROJ" ] && [ "${DISABLE_VISION:-0}" != "1" ]; then
  MMPROJ_ARGS=(
    --mmproj "$MMPROJ"
    --image-min-tokens "${IMAGE_MIN_TOKENS:-1024}"
    --image-max-tokens "${IMAGE_MAX_TOKENS:-1280}"
  )
fi

LORA_ARGS=()
if [ -n "$LORA_SPEC" ]; then
  if [ "${LORA_INIT_WITHOUT_APPLY:-0}" = "1" ]; then
    LORA_ARGS+=(--lora-init-without-apply)
  fi
  LORA_ARGS+=(--lora-scaled "$LORA_SPEC")
fi

SPEC_ARGS=()
if [ "${DISABLE_SPEC:-0}" != "1" ]; then
  SPEC_ARGS=(
    --spec-type "${SPEC_TYPE:-draft-mtp}"
    --spec-draft-n-max "${NMAX:-3}"
    --spec-draft-p-min "${PMIN:-0.2}"
  )
fi

if [[ ${1:-} == --check ]]; then
  CHECK_ARGS=("$BIN_DIR" "$MODEL")
  [ -n "$MMPROJ" ] && [ "${DISABLE_VISION:-0}" != "1" ] && CHECK_ARGS+=("$MMPROJ")
  exec python3 "$(dirname "$0")/../tools/check_gguf.py" "${CHECK_ARGS[@]}"
fi

export LD_LIBRARY_PATH="${BIN_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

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
export GGML_CPU_X16_Q2_K=1
export GGML_CPU_X16_Q3_K=1
export GGML_CPU_X16_Q4_K=1
export GGML_CPU_X16_Q5_K=1
export GGML_CPU_X16_Q6_K=1
export GGML_CPU_X16_Q8_0=1
export GGML_CPU_X16_ATTN3D=1
export GGML_CPU_X16_GEMM=1
export GGML_CPU_NF_PREPK="${GGML_CPU_NF_PREPK:-1}"
export GGML_CPU_X16_CHUNK_MAX="${GGML_CPU_X16_CHUNK_MAX:-32}"
export GGML_CPU_X16_CHUNK_MAX_BATCH=64
export GGML_CPU_X16_MOE_TILE_BATCH=512
export GGML_MP_CPU_CTL=0x2007
export GGML_MP_ROUTER_BF16=1
export GGML_CPU_FA_GQA=2
export GGML_CPU_FA_GQA_VIS=1
export GGML_CPU_FA_GQA_SPARSE="${GGML_CPU_FA_GQA_SPARSE:-1}"
export GGML_LOAD_EVICT_PAGECACHE=1
export LLAMA_ARG_CACHE_RAM="${CACHE_RAM:-4096}"

CMD_PREFIX=()
if [ "${NUMA_INTERLEAVE:-0}" = "1" ] && command -v numactl >/dev/null 2>&1; then
  CMD_PREFIX+=(numactl --interleave=all)
fi
if [ -n "${CPU_SET:-}" ] && command -v taskset >/dev/null 2>&1; then
  CMD_PREFIX+=(taskset -c "$CPU_SET")
fi

exec "${CMD_PREFIX[@]}" "$LLAMA_SERVER" \
  -m "$MODEL" \
  --fit off \
  --load-mode "${LOAD_MODE:-dio}" \
  --lazy-mode "${LAZY_MODE:-off}" \
  --alias "${ALIAS:-qwen4-35b-a3b}" \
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
  --cache-type-k "${CACHE_TYPE_K:-q8_0}" \
  --cache-type-v "${CACHE_TYPE_V:-q8_0}" \
  --metrics \
  --host "${HOST:-127.0.0.1}" \
  --port "${PORT:-8080}" \
  "${MMPROJ_ARGS[@]}" \
  "${SPEC_ARGS[@]}" \
  "${LORA_ARGS[@]}" \
  "$@"
