#!/usr/bin/env bash
set -euo pipefail

export LD_LIBRARY_PATH="/usr/lib64:/usr/lib:${LD_LIBRARY_PATH:-}"
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
ZERO_WAM_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd -P)

: "${ROBOTWIN_ROOT:?Set ROBOTWIN_ROOT to the Robotwin checkout}"

save_root=${1:-${ZERO_WAM_ROOT}/results}
task_name=${2:-stack_blocks_three}
seed=${SEED:-0}
PORT=${PORT:-29056}
TEST_NUM=${TEST_NUM:-100}
# Leave unset to use RoboTwin's task-specific action limit.
rollout_args=()
if [[ -n "${MAX_ROLLOUT_STEPS:-}" ]]; then
  rollout_args+=(--max-rollout-steps "${MAX_ROLLOUT_STEPS}")
fi
ICL_LATENT_ROOT=${ICL_LATENT_ROOT:-${ZERO_WAM_ROOT}/data/HumanGen/human_latents/robotwin}

if [[ "${save_root}" != /* ]]; then
    save_root="${ZERO_WAM_ROOT}/${save_root#./}"
fi

# Robot-demo inference is the default; human mapping remains opt-in.
case "${USE_ICL:-1}" in
  1|true) icl_flag=--use-icl ;;
  0|false) icl_flag=--no-use-icl ;;
  *) echo 'USE_ICL must be 1/true or 0/false' >&2; exit 2 ;;
esac
case "${USE_TARGET_TEXT:-1}" in
  1|true) target_text_flag=--use-target-text ;;
  0|false) target_text_flag=--no-use-target-text ;;
  *) echo 'USE_TARGET_TEXT must be 1/true or 0/false' >&2; exit 2 ;;
esac
icl_args=("$icl_flag" --icl_source "${ICL_SOURCE:-robot}"
  --icl_robot_manifest "${ICL_ROBOT_MANIFEST:-/mnt/oss_models/va_wam_icl/zero-wam/robotwin_demo/icl_demo_train/manifest.json}"
  --icl_text_root "${ICL_TEXT_ROOT:-/mnt/oss_models/va_wam_icl/zero-wam/robotwin_latents/robotwin_clean/training/text_embeddings}"
  --icl_repair_plan "${ICL_REPAIR_PLAN:-/mnt/oss_models/va_wam_icl/zero-wam/runs/robotwin_clean/source_repair_plan.json}")

case "${DEMO_FILES_ON_SERVER:-0}" in
  1|true) icl_args+=(--demo-files-on-server) ;;
  0|false) ;;
  *) echo 'DEMO_FILES_ON_SERVER must be 1/true or 0/false' >&2; exit 2 ;;
esac

export PYTHONPATH="${ZERO_WAM_ROOT}:${ROBOTWIN_ROOT}:${PYTHONPATH:-}"
cd "${ROBOTWIN_ROOT}"

exec env PYTHONWARNINGS=ignore::UserWarning XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
python -m evaluation.robotwin.eval_policy_client_openpi \
    --config "${ROBOTWIN_ROOT}/policy/ACT/deploy_policy.yml" \
    --host "${SERVER_HOST:-127.0.0.1}" \
    --port "${PORT}" \
    --save_root "${save_root}" \
    "${target_text_flag}" \
    --target_text_guidance_scale "${TARGET_TEXT_CFG:-1}" \
    --action_guidance_scale 1 \
    --icl_guidance_scale "${ICL_CFG:-5}" \
    --icl_human_video_map "${ICL_HUMAN_VIDEO_MAP:-${SCRIPT_DIR}/robotwin_icl_human_videos.py}" \
    --icl_latent_root "${ICL_LATENT_ROOT}" \
    "${icl_args[@]}" \
    --icl_seed "${ICL_SEED:-${seed}}" \
    --test_num "${TEST_NUM}" \
    "${rollout_args[@]}" \
    --overrides \
    --task_name "${task_name}" \
    --task_config demo_clean \
    --train_config_name 0 \
    --model_name 0 \
    --ckpt_setting 0 \
    --seed "${seed}" \
    --policy_name ACT
