#!/usr/bin/env bash
# Reusable entry point for the configured local RoboTwin corpus.
set -euo pipefail
cd /mnt/workspace/mxy/Zero-WAM
stage=${1:-all}
case "$stage" in
  all|demos|targets|pairs) ;;
  *) echo 'Usage: bash script/run_robotwin_prepare.sh [all|demos|targets|pairs]' >&2; exit 2 ;;
esac
if [[ "$stage" == all || "$stage" == demos ]]; then
  bash script/run_robotwin_icl_full.sh icl_demo_train
fi
if [[ "$stage" == all || "$stage" == targets ]]; then
  bash script/run_robotwin_targets.sh robotwin_clean
fi
if [[ "$stage" == all || "$stage" == pairs ]]; then
  python script/prepare_robotwin_training.py --stage text
  python script/prepare_robotwin_training.py --stage manifest
fi
