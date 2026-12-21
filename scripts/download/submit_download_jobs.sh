#!/usr/bin/env bash
# Submit strictly serialized, 0-GPU SLURM download jobs on gpu-l20y-sz-full-rdma.
# Never runs concurrent repo downloads; uses independent compute-node egress.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd -- "${SCRIPT_DIR}/../.." && pwd)}"
LOG_DIR="${SLURM_DL_LOG_DIR:-${HOME}/skydive_download_logs}"
mkdir -p "$LOG_DIR"

PARTITION="${SLURM_DL_PARTITION:-gpu-l20y-sz-full-rdma}"
MAX_WORKERS="${SLURM_DL_WORKERS:-3}"

submit() {
  local name="$1"
  local dep="$2"
  local cmd="$3"
  local dep_args=()
  if [[ -n "$dep" ]]; then
    dep_args=(--dependency="afterok:${dep}")
  fi
  sbatch --parsable \
    -J "$name" \
    -p "$PARTITION" \
    --cpus-per-task=4 \
    --mem=16G \
    --time=12:00:00 \
    -o "${LOG_DIR}/${name}-%j.log" \
    -e "${LOG_DIR}/${name}-%j.log" \
    "${dep_args[@]}" \
    --wrap="source ${REPO_ROOT}/scripts/slurm_env.sh && ${cmd}"
}

J_OS=$(submit "skydive-dl-oscore" "" \
  "python ${REPO_ROOT}/scripts/download/download_batch0_datasets.py --targets onestreamer_1m_core --source modelscope --max-workers ${MAX_WORKERS}")
echo "Submitted OneStreamer-Core needed JSONLs (~13.5 MB remaining): job ${J_OS}"

J_P1=$(submit "skydive-dl-p1" "${J_OS}" \
  "python ${REPO_ROOT}/scripts/download/download_models.py --targets p1 --source modelscope --max-workers ${MAX_WORKERS}")
echo "Submitted P1 (Qwen3.5-4B, ~7.5 GB remaining): job ${J_P1} (afterok:${J_OS})"

J_PX=$(submit "skydive-dl-pixmo" "${J_P1}" \
  "python ${REPO_ROOT}/scripts/download/download_batch0_datasets.py --targets pixmo_docs --source modelscope --max-workers ${MAX_WORKERS}")
echo "Submitted P2b (pixmo_docs ~5 GB): job ${J_PX} (afterok:${J_P1})"

J_P3=$(submit "skydive-dl-p3" "${J_PX}" \
  "python ${REPO_ROOT}/scripts/download/download_models.py --targets p3 --source modelscope --max-workers ${MAX_WORKERS}")
echo "Submitted P3 (Qwen4-35B-A3B-FP8 + Qwen3.5-35B-A3B-FP8): job ${J_P3} (afterok:${J_PX})"

J_P4=$(submit "skydive-dl-p4" "${J_P3}" \
  "python ${REPO_ROOT}/scripts/download/download_batch0_datasets.py --targets p4 --source modelscope --max-workers ${MAX_WORKERS}")
echo "Submitted P4 (AgentNet Ubuntu split-zip 73.8 GB): job ${J_P4} (afterok:${J_P3})"

echo "Logs in: ${LOG_DIR}"
