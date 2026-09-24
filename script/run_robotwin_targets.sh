#!/usr/bin/env bash
set -euo pipefail
cd /mnt/workspace/mxy/Zero-WAM
run_name=${1:-robotwin_clean}
[[ "$run_name" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
run_root=/mnt/oss_models/va_wam_icl/zero-wam/runs/$run_name
mkdir -p "$run_root"
if [[ ! -f "/mnt/oss_models/va_wam_icl/zero-wam/robotwin_latents/$run_name/manifest.json" ]]; then
  python -u script/prepare_robotwin_targets.py init --run-name "$run_name" > "$run_root/init.log" 2>&1
fi
# A resumed worker may replace a missing/damaged artifact. Always rerun the
# interval repair and final verification after workers, even for an old run.
python - "$run_root/status.json" <<'STATUS'
import json, sys
from pathlib import Path
p=Path(sys.argv[1])
s=json.loads(p.read_text())
s['status']='encoding_or_resuming'
p.write_text(json.dumps(s,indent=2)+'\n')
STATUS
log_suffix=$(date -u +%Y%m%dT%H%M%S)
worker_pids=()
for rank in 0 1 2 3; do
  device=$((rank % 2))
  python -u script/prepare_robotwin_targets.py worker --run-name "$run_name" --rank "$rank" --world-size 4 --device "cuda:$device" > "$run_root/worker_${rank}_${log_suffix}.log" 2>&1 &
  worker_pids+=("$!")
done
failed=0
for worker_pid in "${worker_pids[@]}"; do
  wait "$worker_pid" || failed=1
done
if (( failed != 0 )); then
  echo 'Some camera encodes failed; auditing source timestamps and attempting only verified interval recovery.' >&2
fi
bash script/finish_robotwin_targets.sh "$run_name"
