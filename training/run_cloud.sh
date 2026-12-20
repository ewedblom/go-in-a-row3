#!/usr/bin/env bash
# One-command cloud GPU launcher for RunPod (and Vast.ai).
# Usage:
#   bash training/run_cloud.sh smoke    # Local CPU/GPU PyTorch sanity check ($0)
#   bash training/run_cloud.sh verify   # Build Rust + run unit/parity tests + 10-step real self-play test
#   bash training/run_cloud.sh pilot    # Stage 1 Pilot: 20,000 steps on 1x GPU
#   bash training/run_cloud.sh main     # Stage 2 Main: 200,000 steps on 1x or Nx GPUs (auto torchrun DDP)
#
# Extra CLI args after the mode are forwarded to train_gumbel.py, e.g.:
#   bash training/run_cloud.sh pilot --num-games 256 --samples-per-step 64
set -euo pipefail

MODE="${1:-smoke}"
if [[ $# -gt 0 ]]; then
  shift
fi
EXTRA_ARGS=("$@")

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONUNBUFFERED=1

echo "[run_cloud] mode=${MODE} root=${ROOT_DIR}"

PIP_FLAGS=()
if python3 -m pip install --help 2>/dev/null | grep -q -- "--break-system-packages"; then
  PIP_FLAGS+=(--break-system-packages)
fi

install_python_deps() {
  # Preserve preinstalled CUDA PyTorch wheel on RunPod images when already >= 2.2
  if python3 -c "import torch; print(f'[run_cloud] Found PyTorch {torch.__version__} (CUDA={torch.cuda.is_available()}, GPUs={torch.cuda.device_count()})')" 2>/dev/null; then
    python3 -m pip install "${PIP_FLAGS[@]}" "numpy>=1.26.0" "onnx>=1.16.0" "onnxruntime>=1.18.0" "maturin>=1.7.0" "tensorboard>=2.16.0"
  else
    python3 -m pip install "${PIP_FLAGS[@]}" --upgrade pip
    python3 -m pip install "${PIP_FLAGS[@]}" -r "${SCRIPT_DIR}/requirements.txt"
  fi
}

ensure_rust() {
  if [[ -f "${HOME}/.cargo/env" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/.cargo/env"
  fi
  if ! command -v cargo >/dev/null 2>&1; then
    echo "[run_cloud] Installing Rust toolchain via rustup..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    # shellcheck disable=SC1091
    source "${HOME}/.cargo/env"
  fi
  echo "[run_cloud] $(rustc --version) | $(cargo --version)"
}

build_gorow_py() {
  ensure_rust
  echo "[run_cloud] Building gorow_py wheel with maturin (works inside or outside virtualenv)..."
  local wheel_dir="${ROOT_DIR}/engine/target/wheels"
  rm -rf "${wheel_dir}"
  mkdir -p "${wheel_dir}"
  (
    cd "${ROOT_DIR}/engine/crates/py"
    maturin build --release --interpreter "$(command -v python3)" --out "${wheel_dir}"
  )
  python3 -m pip install "${PIP_FLAGS[@]}" --force-reinstall --no-deps "${wheel_dir}"/gorow_py-*.whl
  python3 -c "import gorow_py; print('[run_cloud] gorow_py OK:', gorow_py.CELL_COUNT, gorow_py.FEATURE_PLANES)"
}

detect_num_gpus() {
  python3 -c "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)"
}

launch_train() {
  local num_gpus
  num_gpus="$(detect_num_gpus)"
  echo "[run_cloud] Detected CUDA GPUs: ${num_gpus}"
  if [[ "${num_gpus}" -gt 1 ]]; then
    torchrun --standalone --nproc_per_node="${num_gpus}" "${SCRIPT_DIR}/train_gumbel.py" "$@"
  else
    python3 "${SCRIPT_DIR}/train_gumbel.py" "$@"
  fi
}

install_python_deps

if [[ "${MODE}" == "smoke" ]]; then
  cd "${SCRIPT_DIR}"
  python3 model.py
  python3 train_gumbel.py --smoke-test --checkpoint-dir checkpoints ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  python3 export_onnx.py --checkpoint checkpoints/smoke_test.pt --out exports/gorownet_smoke.onnx
  exit 0
fi

build_gorow_py

case "${MODE}" in
  verify)
    echo "[run_cloud] Running Rust workspace unit tests..."
    (cd "${ROOT_DIR}/engine" && cargo test --release)
    echo "[run_cloud] Building gorow-cli..."
    (cd "${ROOT_DIR}/engine" && cargo build --release --bin gorow-cli)
    if command -v node >/dev/null 2>&1; then
      echo "[run_cloud] Running Gate 1 JS<->Rust parity fuzz suite..."
      (cd "${ROOT_DIR}" && node tests/parity.test.js)
    else
      echo "[run_cloud] node not installed; skipping JS parity test (Rust unit tests passed)."
    fi
    echo "[run_cloud] Running end-to-end 10-step real Rust self-play + ONNX export check..."
    cd "${SCRIPT_DIR}"
    python3 train_gumbel.py \
      --steps 10 \
      --batch-size 16 \
      --buffer-capacity 1024 \
      --min-buffer 32 \
      --samples-per-step 8 \
      --num-games 16 \
      --fast-sims 4 \
      --full-sims 8 \
      --fast-actions 4 \
      --full-actions 6 \
      --log-every 2 \
      --checkpoint-dir checkpoints/verify \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
    python3 export_onnx.py --checkpoint checkpoints/verify/latest.pt --out exports/gorownet_verify.onnx
    echo "[run_cloud] VERIFY PASSED! Ready for pilot or main."
    ;;
  pilot)
    echo "[run_cloud] Launching Stage 1 Pilot Gate (20,000 steps)..."
    cd "${SCRIPT_DIR}"
    RESUME_ARGS=()
    if [[ -f "checkpoints/pilot/latest.pt" ]]; then
      echo "[run_cloud] Resuming from checkpoints/pilot/latest.pt"
      RESUME_ARGS=(--resume checkpoints/pilot/latest.pt)
    fi
    launch_train \
      --steps 20000 \
      --batch-size 512 \
      --buffer-capacity 500000 \
      --min-buffer 4096 \
      --samples-per-step 64 \
      --num-games 256 \
      --random-opening-prob 0.6 \
      --random-opening-max-plies 6 \
      --checkpoint-dir checkpoints/pilot \
      ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
    if [[ -f "checkpoints/pilot/latest.pt" ]]; then
      python3 export_onnx.py --checkpoint checkpoints/pilot/latest.pt --out exports/gorownet_pilot.onnx
    fi
    ;;
  main)
    echo "[run_cloud] Launching Stage 2 Main RL Run (200,000 steps)..."
    cd "${SCRIPT_DIR}"
    RESUME_ARGS=()
    if [[ -f "checkpoints/main/latest.pt" ]]; then
      echo "[run_cloud] Resuming from checkpoints/main/latest.pt"
      RESUME_ARGS=(--resume checkpoints/main/latest.pt)
    fi
    launch_train \
      --steps 200000 \
      --batch-size 512 \
      --buffer-capacity 2000000 \
      --min-buffer 4096 \
      --samples-per-step 64 \
      --num-games 256 \
      --random-opening-prob 0.6 \
      --random-opening-max-plies 6 \
      --checkpoint-dir checkpoints/main \
      ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
    if [[ -f "checkpoints/main/latest.pt" ]]; then
      python3 export_onnx.py --checkpoint checkpoints/main/latest.pt --out exports/gorownet_main.onnx
    fi
    ;;
  *)
    echo "Unknown mode: ${MODE}. Use smoke | verify | pilot | main."
    exit 1
    ;;
esac
