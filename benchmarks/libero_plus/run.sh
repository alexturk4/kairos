#!/usr/bin/env bash
set -euo pipefail

export HYDRA_FULL_ERROR=1

export PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export COMMON_ROOT="$(cd "${PROJECT_ROOT}/../common" && pwd)"
export KAIROS_WAM_ROOT="$(cd "${PROJECT_ROOT}/../.." && pwd)"
export KAIROS_WAM_BENCH_ROOT="${PROJECT_ROOT}/kairos_wam"

if [[ -f "${PROJECT_ROOT}/.env" ]]; then
  set -a
  source "${PROJECT_ROOT}/.env"
  set +a
fi

# Shared paths and interpreters.
export KAIROS_MODEL_DIR="${KAIROS_MODEL_DIR:-${KAIROS_WAM_ROOT}/models}"
export LIBERO_PKG_ROOT="${LIBERO_PKG_ROOT:-${PROJECT_ROOT}/third_party/LIBERO-plus}"
export SERVER_PYTHON="${SERVER_PYTHON:-/path/to/kairos-wam/bin/python}"
export KAIROS_WAM_PYTHON="${KAIROS_WAM_PYTHON:-${SERVER_PYTHON}}"
export EVAL_PYTHON="${EVAL_PYTHON:-/path/to/libero-plus-eval/bin/python}"
export PYTHONPATH="${KAIROS_WAM_ROOT}:${KAIROS_WAM_BENCH_ROOT}:${KAIROS_WAM_BENCH_ROOT}/src:${LIBERO_PKG_ROOT}:${PYTHONPATH:-}"
ORIGINAL_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
ORIGINAL_NVIDIA_VISIBLE_DEVICES="${NVIDIA_VISIBLE_DEVICES:-}"

# Work directories and LIBERO config.
_default_output_root="${PROJECT_ROOT}/../../outputs/libero_plus"
mkdir -p "${_default_output_root}"
_default_output_root="$(cd "${_default_output_root}" && pwd)"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${_default_output_root}}"
export EVAL_OUTPUT_ROOT="${EVAL_OUTPUT_ROOT:-${OUTPUT_ROOT}/eval}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${OUTPUT_ROOT}/libero_config}"
mkdir -p "${OUTPUT_ROOT}" "${EVAL_OUTPUT_ROOT}" "${LIBERO_CONFIG_PATH}" "${OUTPUT_ROOT}/libero_datasets"
if [[ ! -f "${LIBERO_CONFIG_PATH}/config.yaml" ]]; then
  cat >"${LIBERO_CONFIG_PATH}/config.yaml" <<EOF
benchmark_root: ${LIBERO_PKG_ROOT}/libero/libero
bddl_files: ${LIBERO_PKG_ROOT}/libero/libero/bddl_files
init_states: ${LIBERO_PKG_ROOT}/libero/libero/init_files
datasets: ${OUTPUT_ROOT}/libero_datasets
assets: ${LIBERO_PKG_ROOT}/libero/libero/assets
EOF
fi

# Shared lock serializes MuJoCo EGL init across eval workers (see libero_utils.py).
export LIBERO_EGL_INIT_LOCK_FILE="${LIBERO_EGL_INIT_LOCK_FILE:-${OUTPUT_ROOT}/mujoco_egl_init.lock}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

# Fields: run_job|category|WAM_GPU_IDS|EVAL_GPU_IDS
# Each WAM_GPU_IDS entry starts one worker; NUM_GPUS is the EVAL_GPU_IDS count.
CATEGORY_SPECS=(
  "run1|Background Textures|0,0,1,1|5,6"
  "run2|Camera Viewpoints|0,0,1,1|0,1"
  "run3|Objects Layout|0,0,1,1|0,1"
  "run4|Robot Initial States|0,0,1,1,2,2,3,3|0,1,2,3"
  "run5|Language Instructions|0,0,1,1|0,1"
  "run6|Light Conditions|0,0,1,1|0,1"
  "run7|Sensor Noise|0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7|0,1,2,3,4,5,6,7"
)

# WAM server options. WAM_GPU_IDS comes from CATEGORY_SPECS unless WAM_GPU_IDS_OVERRIDE is set.
export WAM_PRETRAINED_DIT="${WAM_PRETRAINED_DIT:-${KAIROS_MODEL_DIR}/Kairos-model/kairos-agi/kairos-4B-robot-LIBERO-plus/kairos-4B-robot-LIBERO-plus.safetensors}"
export WAM_HOST="${WAM_HOST:-0.0.0.0}"
export WAM_PORT="${WAM_PORT:-8005}"
if [[ -n "${WAM_XPU_IDS_OVERRIDE:-}" ]]; then
  export WAM_CFG_PATH="${WAM_CFG_PATH:-${PROJECT_ROOT}/configs/libero_wam_infer_config_xpu.py}"
else
  export WAM_CFG_PATH="${WAM_CFG_PATH:-${PROJECT_ROOT}/configs/libero_wam_infer_config.py}"
fi
export QW_DROP_IMG_IN_VLM="${QW_DROP_IMG_IN_VLM:-1}"
export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS="${TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS:-ATEN,TRITON,CPP}"

# Evaluation/client options. EVAL_GPU_IDS comes from CATEGORY_SPECS unless EVAL_GPU_IDS_OVERRIDE is set.
export MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU:-1}"
export TASK_CONFIG="${TASK_CONFIG:-libero_uncond_2cam224_1e-4}"
export MODEL_CONFIG="${MODEL_CONFIG:-external_model_adapter}"
export CKPT="${CKPT:-/nothing/to/load}"
export DATASET_STATS_PATH="${DATASET_STATS_PATH:-${PROJECT_ROOT}/libero_plus_dataset_stats.json}"
export NUM_TRIALS="${NUM_TRIALS:-50}"
export EVAL_SUITE="${EVAL_SUITE:-libero_mix}"
export START_FROM="${START_FROM:-}"
export CREATE_LISTS_ONLY="${CREATE_LISTS_ONLY:-0}"
export SKIP_SUMMARIZE="${SKIP_SUMMARIZE:-0}"
export MONITORING_INTERVAL="${MONITORING_INTERVAL:-1}"
export STATUS_INTERVAL="${STATUS_INTERVAL:-10}"

usage() {
  cat <<'EOF'
Usage:
  bash run.sh [options] [CATEGORY_OR_RUN_ID ...]

Options:
  --list                    Print category/GPU defaults and exit.
  --max-tasks N              Keep the first N tasks per category (positive integer).
  -h, --help                Show this help.

Examples:
  bash run.sh
  bash run.sh "Background Textures" "Sensor Noise"
  bash run.sh run1 run7
  bash run.sh --max-tasks 5 run1 run7
  WAM_GPU_IDS_OVERRIDE=2,3 EVAL_GPU_IDS_OVERRIDE=2,3 bash run.sh run2
  WAM_XPU_IDS_OVERRIDE=0,1 EVAL_XPU_IDS_OVERRIDE=2,3 bash run.sh run2

GPU selection (physical CUDA IDs, not indices within CUDA_VISIBLE_DEVICES):
  WAM_GPU_IDS_OVERRIDE       Override WAM workers for every selected category.
                            Repeated IDs launch multiple workers on that GPU.
  EVAL_GPU_IDS_OVERRIDE      Override evaluation GPUs for every selected category.
                            The number of IDs sets the parallel eval GPU count.
  EVAL_GPU_ID_MODE=as_is     Skip the CUDA visibility check on evaluation GPUs.
  MAX_TASKS_PER_GPU          Concurrent eval workers per GPU (default: 1).
  CUDA_VISIBLE_DEVICES alone does not override the per-category GPU settings.

XPU selection:
  WAM_XPU_IDS_OVERRIDE       Level Zero IDs for WAM workers (repeated IDs allowed).
                            Defaults WAM_CFG_PATH to the XPU inference config.
  EVAL_XPU_IDS_OVERRIDE      Global EGL device IDs for Intel evaluation rendering,
                            not Level Zero IDs; EGL ordering may differ.
                            Skips the CUDA check; defaults to system EGL and
                            physical EGL device ID mode. Eval tensors use CPU
                            when CUDA is unavailable.
  XPU overrides take precedence over GPU overrides for the same role,
  including GPU defaults loaded from .env.
  Explicit WAM_CFG_PATH and LIBERO_EGL_* settings are preserved.
EOF
}

print_spec() {
  local run_job category wam_gpu_ids eval_gpu_ids
  IFS='|' read -r run_job category wam_gpu_ids eval_gpu_ids <<<"$1"
  printf '%-5s | %-22s | WAM_GPU_IDS=%-35s | EVAL_GPU_IDS=%s\n' \
    "${run_job}" "${category}" "${wam_gpu_ids}" "${eval_gpu_ids}"
}

list_categories() {
  local spec
  for spec in "${CATEGORY_SPECS[@]}"; do
    print_spec "${spec}"
  done
}

check_eval_gpus() {
  local ids="$1" need="$2" have
  [[ "${EVAL_GPU_ID_MODE:-auto}" == "as_is" ]] && return 0
  have="$(CUDA_VISIBLE_DEVICES="${ids}" "${EVAL_PYTHON}" -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null | tail -n 1)" || have=0
  if [[ ! "${have}" =~ ^[0-9]+$ ]] || (( have < need )); then
    echo "[gpu] ERROR: EVAL_GPU_IDS=${ids} exposes ${have}/${need} CUDA device(s)." >&2
    echo "[gpu] Set EVAL_GPU_IDS_OVERRIDE=..., or EVAL_GPU_ID_MODE=as_is if this detection is wrong." >&2
    exit 2
  fi
}

find_category_spec() {
  local wanted="$1"
  local spec run_job category rest

  for spec in "${CATEGORY_SPECS[@]}"; do
    IFS='|' read -r run_job category rest <<<"${spec}"
    if [[ "${wanted}" == "${category}" || "${wanted}" == "${run_job}" || "${wanted}" == "${run_job#run}" ]]; then
      printf '%s\n' "${spec}"
      return 0
    fi
  done

  return 1
}

validate_checkpoint() {
  if [[ -z "${WAM_PRETRAINED_DIT:-}" ]]; then
    echo "[${RUN_JOB}] ERROR: WAM_PRETRAINED_DIT is not set" >&2
    exit 1
  fi
  if [[ ! -f "${WAM_PRETRAINED_DIT}" ]]; then
    echo "[${RUN_JOB}] ERROR: checkpoint not found: ${WAM_PRETRAINED_DIT}" >&2
    exit 1
  fi
}

cleanup_server() {
  if [[ -n "${WAM_SERVER_PID:-}" ]] && kill -0 "${WAM_SERVER_PID}" 2>/dev/null; then
    echo "[cleanup] stopping WAM service pid=${WAM_SERVER_PID}"
    kill "${WAM_SERVER_PID}" 2>/dev/null || true
    sleep 2
    kill -9 "${WAM_SERVER_PID}" 2>/dev/null || true
  fi
}

source "${COMMON_ROOT}/scripts/egl_preflight.sh"

SELECTED_SPECS=()
MAX_TASKS_PER_CATEGORY=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --list) list_categories; exit 0 ;;
    --max-tasks)
      if [[ ! "${2:-}" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: --max-tasks requires a positive integer" >&2
        exit 2
      fi
      MAX_TASKS_PER_CATEGORY="$2"
      shift
      ;;
    *)
      if ! spec="$(find_category_spec "$1")"; then
        echo "[run_all] ERROR: unknown category or run id: $1" >&2
        echo "[run_all] Available categories:" >&2
        list_categories >&2
        exit 2
      fi
      SELECTED_SPECS+=("${spec}")
      ;;
  esac
  shift
done

if [[ ${#SELECTED_SPECS[@]} -eq 0 ]]; then
  SELECTED_SPECS=("${CATEGORY_SPECS[@]}")
fi

run_category() (
  local spec="$1"
  local run_job category wam_gpu_ids eval_gpus
  local run_ts workdir batch_output_dir wam_log
  local -a eval_gpu_list server_args client_args

  IFS='|' read -r run_job category wam_gpu_ids eval_gpus <<<"${spec}"

  export RUN_JOB="${run_job}"
  export WAM_GPU_IDS="${WAM_XPU_IDS_OVERRIDE:-${WAM_GPU_IDS_OVERRIDE:-${wam_gpu_ids}}}"
  validate_checkpoint
  eval_gpus="${EVAL_XPU_IDS_OVERRIDE:-${EVAL_GPU_IDS_OVERRIDE:-${eval_gpus}}}"
  IFS=',' read -r -a eval_gpu_list <<<"${eval_gpus}"
  export NUM_GPUS="${#eval_gpu_list[@]}"
  if [[ -z "${EVAL_XPU_IDS_OVERRIDE:-}" ]]; then
    check_eval_gpus "${eval_gpus}" "${NUM_GPUS}"
  fi

  run_ts="${RUN_JOB}_$(date +%Y%m%d_%H%M%S)"
  workdir="${OUTPUT_ROOT}/${RUN_JOB}"
  wam_log="${WAM_LOG:-${workdir}/wam_server.log}"
  batch_output_dir="${EVAL_OUTPUT_DIR:-${EVAL_OUTPUT_ROOT}/${TASK_CONFIG}/by_category_${run_ts}}"

  export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${workdir}/torch_inductor_cache}"
  export CUDA_VISIBLE_DEVICES="${eval_gpus}"
  export MODEL_ENDPOINT="${MODEL_ENDPOINT:-http://127.0.0.1:${WAM_PORT}}"
  export EVAL_OUTPUT_DIR="${batch_output_dir}"

  mkdir -p "${workdir}" "${TORCHINDUCTOR_CACHE_DIR}" "$(dirname "${wam_log}")" "${batch_output_dir}"

  echo "[${RUN_JOB}] category=${category}"
  echo "[${RUN_JOB}] server_python=${SERVER_PYTHON}"
  echo "[${RUN_JOB}] eval_python=${EVAL_PYTHON}"
  echo "[${RUN_JOB}] wam_gpus=${WAM_GPU_IDS} eval_gpu_ids=${eval_gpus} num_gpus=${NUM_GPUS} max_tasks_per_gpu=${MAX_TASKS_PER_GPU} endpoint=${MODEL_ENDPOINT}"
  echo "[${RUN_JOB}] wam_xpu_ids=${WAM_XPU_IDS_OVERRIDE:-unset} eval_xpu_egl_ids=${EVAL_XPU_IDS_OVERRIDE:-unset}"
  echo "[${RUN_JOB}] inherited CUDA_VISIBLE_DEVICES=${ORIGINAL_CUDA_VISIBLE_DEVICES} NVIDIA_VISIBLE_DEVICES=${ORIGINAL_NVIDIA_VISIBLE_DEVICES}"
  echo "[${RUN_JOB}] checkpoint=${WAM_PRETRAINED_DIT}"
  echo "[${RUN_JOB}] output_root=${OUTPUT_ROOT}"
  echo "[${RUN_JOB}] eval_output_dir=${batch_output_dir}"
  echo "[${RUN_JOB}] dataset_stats_path=${DATASET_STATS_PATH}"
  echo "[${RUN_JOB}] mujoco_gl=${MUJOCO_GL} pyopengl_platform=${PYOPENGL_PLATFORM} egl_vendor=${LIBERO_EGL_VENDOR_MODE_RESOLVED:-unset} egl_device_id_mode=${LIBERO_EGL_DEVICE_ID_MODE:-local}"

  libero_preflight_egl_devices
  libero_preflight_worker_render_contexts "${RUN_JOB}" "${eval_gpus}"

  server_args=(--host "${WAM_HOST}" --port "${WAM_PORT}")
  (
    cd "${COMMON_ROOT}"
    exec "${SERVER_PYTHON}" -m uvicorn wam_service.server_multi_gpu:app "${server_args[@]}"
  ) >>"${wam_log}" 2>&1 &
  WAM_SERVER_PID=$!
  echo "[${RUN_JOB}] WAM server pid=${WAM_SERVER_PID} log=${wam_log}"

  trap cleanup_server EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  bash "${COMMON_ROOT}/scripts/wait_wam_ready.sh"

  client_args=(
    "${KAIROS_WAM_BENCH_ROOT}/experiments/libero/run_libero_plus_by_category.py"
    --output-dir "${batch_output_dir}"
    --suite "${EVAL_SUITE}"
    --categories "${category}"
  )
  if [[ -n "${MAX_TASKS_PER_CATEGORY}" ]]; then
    client_args+=(--max-tasks "${MAX_TASKS_PER_CATEGORY}")
  fi
  if [[ -n "${START_FROM}" ]]; then
    client_args+=(--start-from "${START_FROM}")
  fi
  if [[ "${CREATE_LISTS_ONLY}" == "1" ]]; then
    client_args+=(--create-lists-only)
  fi
  if [[ "${SKIP_SUMMARIZE}" == "1" ]]; then
    client_args+=(--skip-summarize)
  fi
  client_args+=(
    --
    "task=${TASK_CONFIG}"
    "model=${MODEL_CONFIG}"
    "model.endpoint=${MODEL_ENDPOINT}"
    "ckpt=${CKPT}"
    "EVALUATION.dataset_stats_path=${DATASET_STATS_PATH}"
    "EVALUATION.num_trials=${NUM_TRIALS}"
    "MULTIRUN.num_gpus=${NUM_GPUS}"
    "MULTIRUN.max_tasks_per_gpu=${MAX_TASKS_PER_GPU}"
  )

  cd "${KAIROS_WAM_BENCH_ROOT}"
  "${EVAL_PYTHON}" "${client_args[@]}"
)

echo "[run_all] selected categories:"
for spec in "${SELECTED_SPECS[@]}"; do
  print_spec "${spec}"
done

if [[ -n "${EVAL_XPU_IDS_OVERRIDE:-}" ]]; then
  export LIBERO_EGL_VENDOR_MODE="${LIBERO_EGL_VENDOR_MODE:-system}"
  export LIBERO_EGL_DEVICE_ID_MODE="${LIBERO_EGL_DEVICE_ID_MODE:-physical}"
fi

libero_configure_egl_backend

for spec in "${SELECTED_SPECS[@]}"; do
  run_category "${spec}"
done
