#!/usr/bin/env bash
# Modified for GeoDP3: resolve the single-layer policy directory independently of CWD.
set -euo pipefail
if [ "$#" -ne 6 ]; then
  echo "Usage: $0 TASK TASK_CONFIG CHECKPOINT_SETTING NUM_DEMOS SEED GPU" >&2
  exit 2
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROBOTWIN_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [ ! -f "${ROBOTWIN_ROOT}/script/eval_policy.py" ]; then
  echo "RoboTwin runner not found: ${ROBOTWIN_ROOT}/script/eval_policy.py" >&2
  echo "Copy policy/GeoDP3 into your RoboTwin checkout's policy/ directory first." >&2
  exit 1
fi
cd "${ROBOTWIN_ROOT}"
export CUDA_VISIBLE_DEVICES="$6"
export HYDRA_FULL_ERROR=1
python script/eval_policy.py --config "${SCRIPT_DIR}/deploy_policy.yml" \
  --overrides --task_name "$1" --task_config "$2" --ckpt_setting "$3" \
  --expert_data_num "$4" --seed "$5" --policy_name GeoDP3
