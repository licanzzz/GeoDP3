#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 4 ]; then
  echo "Usage: $0 {robotwin|adroit|metaworld} TASK SEED GPU [Hydra overrides...]" >&2
  exit 2
fi
benchmark="$1"; task="$2"; seed="$3"; gpu="$4"; shift 4
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="$gpu"
export HYDRA_FULL_ERROR=1
: "${GEODP3_DATA_DIR:?Set GEODP3_DATA_DIR to an absolute dataset directory}"
case "$benchmark" in
  robotwin) entry=train1.py; config=geo_dp3; overrides=("task_name=$task");;
  adroit) entry=train.py; config=geo_dp3_adroit; overrides=("task=$task");;
  metaworld) entry=train.py; config=geo_dp3_metaworld; overrides=("task=$task");;
  *) echo "Unknown benchmark: $benchmark" >&2; exit 2;;
esac
python "Geo-3D-Diffusion-Policy/$entry" --config-name="$config" \
  "${overrides[@]}" "training.seed=$seed" logging.mode=offline \
  "hydra.run.dir=outputs/${benchmark}/${task}/seed${seed}" "$@"
