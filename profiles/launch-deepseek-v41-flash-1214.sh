#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1214 (or 1017) on a 4-socket AVX-512 VNNI CPU host
# using the SR950 Hyper v15.5 engine (llama.cpp-b13005-sr950-hyper-v15.5.patch).
#
# Reference configuration (4x Xeon Gold 6242, 64 physical cores, 755 GiB DDR4):
#   - Main weights: lossless native MXFP4 routed experts + Q8_0 trunk (e.g. UD-Q4_K_XL)
#   - Engram table (--ple): Q5_K / Q6_K / IQ4_NL (do NOT use MXFP8 type-43 files;
#     ggml type 43 collides with F8_E4M3 in upstream llama.cpp)
#   - Speculative drafter: matching DeepSeek-V4.1-Flash DSpark (Q8_0 or BF16;
#     Hyper v14.5 repacks BF16 fc.weight / joint_proj.weight to NF4-prepk on load)
#   - Optional vision projector (--mmproj) and zero-AllReduce META TP LoRA (--lora-scaled)
#
# Usage:
#   LLAMA_SERVER=/path/to/build-hyper/bin/llama-server \
#   MODEL=/path/to/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf \
#   ENGRAM=/path/to/DeepSeek-V4.1-Flash-1214-engram-Q5_K.gguf_file \
#   DRAFT=/path/to/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
#   MMPROJ=/path/to/mmproj-BF16.gguf \
#   ./profiles/launch-deepseek-v41-flash-1214.sh
#
# Run with `--check` as the first argument to validate GGUF metadata before launch.
set -euo pipefail

: "${LLAMA_SERVER:?set LLAMA_SERVER to the patched llama-server binary}"
: "${MODEL:?set MODEL to the first GGUF shard}"

BIN_DIR="$(cd "$(dirname "$LLAMA_SERVER")" && pwd)"
THREADS="${THREADS:-15}"
DEVICES="${DEVICES:-CPU-NUMA0,CPU-NUMA1,CPU-NUMA2,CPU-NUMA3}"
TENSOR_SPLIT="${TENSOR_SPLIT:-1,1,1,1}"

ENGRAM="${ENGRAM:-}"
MMPROJ="${MMPROJ:-}"
DRAFT="${DRAFT:-}"
LORA_SPEC="${LORA_SPEC:-}"
SLOT_SAVE_PATH="${SLOT_SAVE_PATH:-}"

SLOT_SAVE_ARGS=()
if [ -n "$SLOT_SAVE_PATH" ]; then
  mkdir -p "$SLOT_SAVE_PATH"
  SLOT_SAVE_ARGS=(--slot-save-path "$SLOT_SAVE_PATH")
fi

PLE_ARGS=()
if [ -n "$ENGRAM" ]; then
  PLE_ARGS=(--ple "$ENGRAM")
fi

MMPROJ_ARGS=()
if [ -n "$MMPROJ" ] && [ "${DISABLE_VISION:-0}" != "1" ]; then
  MMPROJ_ARGS=(--mmproj "$MMPROJ")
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
  if [ -n "$DRAFT" ]; then
    SPEC_ARGS=(
      --spec-type "${SPEC_TYPE:-ngram-mod,draft-dspark}"
      --spec-ngram-mod-n-match "${NGRAM_MATCH:-16}"
      --spec-ngram-mod-n-min "${NGRAM_MIN:-4}"
      --spec-ngram-mod-n-max "${NGRAM_MAX:-12}"
      --spec-draft-model "$DRAFT"
      --spec-draft-device "$DEVICES"
      --spec-draft-ngl all
      --spec-draft-type-k "${CACHE_TYPE_K:-f16}"
      --spec-draft-type-v "${CACHE_TYPE_V:-f16}"
      --spec-draft-n-max "${NMAX:-10}"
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
  CHECK_ARGS=("$BIN_DIR")
  [ -n "$ENGRAM" ] && CHECK_ARGS+=(--ple "$ENGRAM")
  CHECK_ARGS+=("$MODEL")
  [ -n "$MMPROJ" ] && [ "${DISABLE_VISION:-0}" != "1" ] && CHECK_ARGS+=("$MMPROJ")
  [ -n "$DRAFT" ] && [ "${DISABLE_SPEC:-0}" != "1" ] && CHECK_ARGS+=("$DRAFT")
  exec python3 "$(dirname "$0")/../tools/check_gguf.py" "${CHECK_ARGS[@]}"
fi

export LD_LIBRARY_PATH="${BIN_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 4-socket NUMA tensor parallelism (leave 1 physical core free per socket)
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

# AVX-512 VNNI x16 kernels + L1-prepacked zero-spill NF4 trunk/output/DSpark
export GGML_CPU_X16_MXFP4=1
export GGML_CPU_X16_Q2_K=1
export GGML_CPU_X16_Q3_K=1
export GGML_CPU_X16_Q4_K=1
export GGML_CPU_X16_Q5_K=1
export GGML_CPU_X16_Q6_K=1
export GGML_CPU_X16_Q8_0=1
export GGML_CPU_X16_ATTN3D=1
export GGML_CPU_X16_GEMM=1
export GGML_CPU_NF_TRUNK="${GGML_CPU_NF_TRUNK:-nf4}"
export GGML_CPU_NF_OUTPUT="${GGML_CPU_NF_OUTPUT:-nf4}"
export GGML_CPU_NF_DSPARK="${GGML_CPU_NF_DSPARK:-nf4}"
export GGML_CPU_NF_INCLUDE_Q8="${GGML_CPU_NF_INCLUDE_Q8:-1}"
export GGML_CPU_NF_EXPS="${GGML_CPU_NF_EXPS:-0}"
export GGML_CPU_NF_PREPK="${GGML_CPU_NF_PREPK:-1}"
export GGML_CPU_X16_CHUNK_MAX="${GGML_CPU_X16_CHUNK_MAX:-32}"
export GGML_CPU_X16_CHUNK_MAX_BATCH=64
export GGML_CPU_X16_MOE_TILE_BATCH=512
export GGML_MP_CPU_CTL=0x2007
export GGML_MP_ROUTER_BF16=1

# Zero-copy two-segment shared-raw + sparse DSA FA_GQA & fused hyper-connections
export GGML_CPU_FA_GQA=2
export GGML_CPU_FA_GQA_VIS=1
export GGML_CPU_FA_GQA_PACKED="${GGML_CPU_FA_GQA_PACKED:-1}"
export GGML_CPU_FA_GQA_KBLOCK="${GGML_CPU_FA_GQA_KBLOCK:-1}"
export GGML_CPU_FA_GQA_FUSED="${GGML_CPU_FA_GQA_FUSED:-3}"
export GGML_CPU_FA_GQA_FUSED_MIN_KV="${GGML_CPU_FA_GQA_FUSED_MIN_KV:-64}"
export GGML_CPU_FA_GQA_TWO_SEG="${GGML_CPU_FA_GQA_TWO_SEG:-1}"
export GGML_CPU_FA_GQA_TWO_SEG_IDX="${GGML_CPU_FA_GQA_TWO_SEG_IDX:-1}"
export GGML_CPU_FA_GQA_H16="${GGML_CPU_FA_GQA_H16:-1}"
export GGML_CPU_FUSED_MOE_DOWN="${GGML_CPU_FUSED_MOE_DOWN:-1}"
export GGML_CPU_MM_PERM_CONT_FUSION="${GGML_CPU_MM_PERM_CONT_FUSION:-1}"
export GGML_CPU_X16_PREFILL_CHUNK_OPT="${GGML_CPU_X16_PREFILL_CHUNK_OPT:-1}"
export GGML_CPU_FA_GQA_SPARSE="${GGML_CPU_FA_GQA_SPARSE:-1}"
export GGML_CPU_DSV41_INDEXER_TP="${GGML_CPU_DSV41_INDEXER_TP:-1}"
export GGML_CPU_DSV41_CAND_PREMASK="${GGML_CPU_DSV41_CAND_PREMASK:-1}"
export GGML_CPU_DSV41_FAST_GATHER="${GGML_CPU_DSV41_FAST_GATHER:-1}"
export GGML_CPU_HC_MIXES_FUSED="${GGML_CPU_HC_MIXES_FUSED:-1}"
export GGML_LOAD_EVICT_PAGECACHE=1
export LLAMA_DSV41_SPARSE=1
export LLAMA_ARG_CACHE_RAM="${CACHE_RAM:-16384}"

# Strictly exact (tree_margin=1.0) 4-beam Markov-tree DSpark speculation
# Physical MoE marginal verify cost calibration (0.20/0.22 matches real T(4)/T(1) ~= 1.75x!)
export GGML_DSPARK_TREE="${GGML_DSPARK_TREE:-1}"
export GGML_DSPARK_TREE_SIZE="${GGML_DSPARK_TREE_SIZE:-16}"
export GGML_DSPARK_BEAMS="${GGML_DSPARK_BEAMS:-4}"
export GGML_DSPARK_COST_ALPHA="${GGML_DSPARK_COST_ALPHA:-0.20}"
export GGML_DSPARK_COST_ALPHA_HI="${GGML_DSPARK_COST_ALPHA_HI:-0.22}"
export GGML_DSPARK_CTL="${DSPARK_CTL:-/tmp/sr950_hyper_dsv41_dspark_ctl}"
if [ ! -f "$GGML_DSPARK_CTL" ]; then
  echo "0.20 8 0.20 10 0.22 1.0 1 0.25" > "$GGML_DSPARK_CTL"
fi

exec "$LLAMA_SERVER" \
  -m "$MODEL" \
  "${PLE_ARGS[@]}" \
  --alias "${ALIAS:-deepseek-v4.1-flash-1214}" \
  --load-mode "${LOAD_MODE:-mmap}" \
  --fit off \
  --device "$DEVICES" \
  --split-mode tensor \
  --tensor-split "$TENSOR_SPLIT" \
  -ngl 999 \
  -t "$THREADS" \
  --threads-batch "$THREADS" \
  -c "${CTX_SIZE:-262144}" \
  -b "${BATCH:-2048}" \
  -ub "${UBATCH:-1024}" \
  -np "${NP:-1}" \
  --temp "${TEMP:-1.0}" \
  --top-p "${TOP_P:-1.0}" \
  --flash-attn on \
  --cache-type-k "${CACHE_TYPE_K:-f16}" \
  --cache-type-v "${CACHE_TYPE_V:-f16}" \
  --jinja \
  --reasoning-format deepseek \
  --metrics \
  --host "${HOST:-127.0.0.1}" \
  --port "${PORT:-8080}" \
  "${MMPROJ_ARGS[@]}" \
  "${SLOT_SAVE_ARGS[@]}" \
  "${SPEC_ARGS[@]}" \
  "${LORA_ARGS[@]}" \
  "$@"
