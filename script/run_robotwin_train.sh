#!/usr/bin/env bash
# Invoke once per node. DLC supplies node-level WORLD_SIZE/RANK; torchrun
# supplies process-level WORLD_SIZE/RANK/LOCAL_RANK to wan_va.train.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export WANDB_PROJECT=${WANDB_PROJECT:-zero-wam-with-robot-demonstration}
variant=icl
if [[ $# -gt 0 && ${1} != -* ]]; then
  case "$1" in
    icl|no_icl)
      variant=$1
      shift
      ;;
    *)
      echo "Unknown variant '$1'; expected one of: no_icl, icl." >&2
      exit 2
      ;;
  esac
fi
mode=auto
dry_run=0
num_steps=50000
train_args=()
while (( $# )); do
  case "$1" in
    --local) mode=local ;;
    --dlc) mode=dlc ;;
    --dry-run) dry_run=1 ;;
    --num-steps)
      (( $# >= 2 )) || { echo '--num-steps requires a positive integer.' >&2; exit 2; }
      num_steps=$2
      shift
      ;;
    --num-steps=*) num_steps=${1#*=} ;;
    *) train_args+=("$1") ;;
  esac
  shift
done
[[ "$num_steps" =~ ^[1-9][0-9]*$ ]] || { echo '--num-steps requires a positive integer.' >&2; exit 2; }
if [[ -n ${LOCAL_RANK:-} ]]; then
  echo 'Run this launcher once per node, not inside another torchrun worker.' >&2
  exit 2
fi
if [[ "$mode" == auto ]]; then
  if [[ -n ${MASTER_ADDR:-} && -n ${MASTER_PORT:-} && -n ${WORLD_SIZE:-} && -n ${RANK:-} && -n ${NPROC_PER_NODE:-} ]]; then
    mode=dlc
  elif [[ -n ${WORLD_SIZE:-} || -n ${RANK:-} ]]; then
    echo 'Incomplete DLC environment; provide all five DLC variables or explicitly use --local.' >&2
    exit 2
  else
    mode=local
  fi
fi
nproc=${NPROC_PER_NODE:-2}
[[ "$nproc" =~ ^[1-9][0-9]*$ ]] || { echo 'NPROC_PER_NODE must be positive.' >&2; exit 2; }
launch=(torchrun --nproc_per_node="$nproc")
if [[ "$mode" == dlc ]]; then
  : "${MASTER_ADDR:?DLC requires MASTER_ADDR}" "${MASTER_PORT:?DLC requires MASTER_PORT}"
  : "${WORLD_SIZE:?DLC requires node count WORLD_SIZE}" "${RANK:?DLC requires node RANK}"
  : "${NPROC_PER_NODE:?DLC requires NPROC_PER_NODE}"
  [[ "$WORLD_SIZE" =~ ^[1-9][0-9]*$ && "$RANK" =~ ^[0-9]+$ && "$MASTER_PORT" =~ ^[0-9]+$ ]] || exit 2
  (( 10#$RANK < 10#$WORLD_SIZE && 10#$MASTER_PORT > 0 && 10#$MASTER_PORT <= 65535 )) || exit 2
  launch+=(--nnodes="$WORLD_SIZE" --node_rank="$RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT")
else
  launch+=(--standalone)
  if [[ "$variant" == icl && "$nproc" == 2 ]]; then
    export ROBOTWIN_OPT_RESIDENT_MOMENT_GIB=${ROBOTWIN_OPT_RESIDENT_MOMENT_GIB:-auto}
  fi
  # A full FSDP checkpoint and a BF16 export share the local host's RAM.
  export ROBOTWIN_TRIM_CHECKPOINT_MEMORY=${ROBOTWIN_TRIM_CHECKPOINT_MEMORY:-1}
  if [[ "$ROBOTWIN_TRIM_CHECKPOINT_MEMORY" == 1 ]]; then
    export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}
    export MALLOC_MMAP_THRESHOLD_=${MALLOC_MMAP_THRESHOLD_:-131072}
    export MALLOC_TRIM_THRESHOLD_=${MALLOC_TRIM_THRESHOLD_:-131072}
  fi
fi
# Prevent node-level DLC variables from leaking into the process-level trainer.
unset RANK WORLD_SIZE LOCAL_WORLD_SIZE
run_name=${RUN_NAME:-robotwin_${variant}_$(date -u +%Y%m%d)_steps${num_steps}}
[[ "$run_name" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'RUN_NAME must contain only letters, digits, underscores or hyphens.' >&2; exit 2; }
output_root=${ZERO_WAM_RUNS_ROOT:-/mnt/oss_models/va_wam_icl/zero-wam/runs}
case "$variant" in
  no_icl)
    config_name=robotwin_train
    datasets=robotwin:1.0
    icl_option=--no-use-icl
    ;;
  icl)
    config_name=robotwin_icl_train
    datasets=robotwin_icl:1.0
    icl_option=--use-icl
    ;;
esac
launch+=(-m wan_va.train --config-name "$config_name" --datasets "$datasets"
  --model-path "${MODEL_PATH:-/mnt/oss_models/va_wam_icl/zero-wam}"
  --save-root "$output_root/$run_name" --run-name "$run_name"
  --num-steps "$num_steps"
  --wandb-project "$WANDB_PROJECT"
  --wandb-api-key-file "${WANDB_API_KEY_FILE:-/mnt/data/mxy/secrets/wandb_api_key}"
  "$icl_option" "${train_args[@]}")
if (( dry_run )); then
  printf '%q ' "${launch[@]}"
  printf '\n'
  exit 0
fi
exec "${launch[@]}"
