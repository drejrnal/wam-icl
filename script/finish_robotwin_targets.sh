#!/usr/bin/env bash
set -euo pipefail
cd /mnt/workspace/mxy/Zero-WAM
run_name=${1:-robotwin_clean}
[[ "$run_name" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
run_root=/mnt/oss_models/va_wam_icl/zero-wam/runs/$run_name
if python - "$run_root/status.json" <<'CHECK'
import json,sys
from pathlib import Path
try:
    s=json.loads(Path(sys.argv[1]).read_text())
    ready=s.get('status') in ('encoded_and_verified','complete') and s.get('camera_latents')==7500
except (OSError,ValueError):
    ready=False
sys.exit(0 if ready else 1)
CHECK
then
  echo 'Target encoding and verification are already complete.'
  exit 0
fi
if [[ ! -f "$run_root/source_repair_plan.json" ]]; then
  python -u script/audit_robotwin_source_videos.py --run-name "$run_name" > "$run_root/source_video_audit.log" 2>&1
fi
python -u script/repair_robotwin_target_intervals.py --run-name "$run_name" > "$run_root/interval_repair.log" 2>&1
python -u script/prepare_robotwin_targets.py verify --run-name "$run_name" --device cuda:0 > "$run_root/verify.log" 2>&1
