#!/usr/bin/env bash
set -euo pipefail
cd /mnt/workspace/mxy/Zero-WAM
run_name=${1:?Usage: bash script/run_robotwin_icl_full.sh RUN_NAME}
if [[ ! "$run_name" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo 'Run name must contain only letters, digits, underscores or hyphens' >&2
  exit 2
fi
run_root=/mnt/oss_models/va_wam_icl/zero-wam/runs/$run_name
mkdir -p "$run_root"
python script/prepare_robotwin_icl_full.py init --run-name "$run_name" > "$run_root/init.log" 2>&1
python -u script/prepare_robotwin_icl_full.py worker --run-name "$run_name" --rank 0 --world-size 2 --device cuda:0 > "$run_root/worker_0.log" 2>&1 &
worker_zero=$!
python -u script/prepare_robotwin_icl_full.py worker --run-name "$run_name" --rank 1 --world-size 2 --device cuda:1 > "$run_root/worker_1.log" 2>&1 &
worker_one=$!
exit_zero=0
exit_one=0
wait "$worker_zero" || exit_zero=$?
wait "$worker_one" || exit_one=$?
if (( exit_zero != 0 || exit_one != 0 )); then
  echo "Encoding failed: worker 0=$exit_zero, worker 1=$exit_one; inspect worker logs and resume with the same run name." >&2
  exit 1
fi
python -u script/prepare_robotwin_icl_full.py review --run-name "$run_name" --device cuda:0 > "$run_root/reconstruction.log" 2>&1
echo 'Encoding and 10 reconstruction checks completed; visual inspection remains to be recorded.'
