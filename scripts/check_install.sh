#!/usr/bin/env bash
set -euo pipefail

ROOT="${FLASHVSR_ROOT:-/agent-data/flashvsr}"
MODEL_DIR="${ROOT}/models/FlashVSR-v1.1"
PYTHON="${ROOT}/.venv/bin/python"

fail=0
check_path() {
  if [[ -e "$1" ]]; then
    printf 'OK   %s\n' "$1"
  else
    printf 'MISS %s\n' "$1"
    fail=1
  fi
}

check_path "${PYTHON}"
check_path "${ROOT}/service/flashvsr_worker.py"
check_path "${ROOT}/service/flashvsr_engine.py"
check_path "${ROOT}/service/run_flashvsr.py"
check_path "${MODEL_DIR}/LQ_proj_in.ckpt"
check_path "${MODEL_DIR}/TCDecoder.ckpt"
check_path "${MODEL_DIR}/Wan2.1_VAE.pth"
check_path "${MODEL_DIR}/diffusion_pytorch_model_streaming_dmd.safetensors"

if [[ -x "${PYTHON}" ]]; then
  "${PYTHON}" - <<'PY' || fail=1
import sys
try:
    import torch
except Exception as exc:
    print(f"FAIL torch import: {exc}")
    raise SystemExit(1)
print(f"OK   python {sys.version.split()[0]}")
print(f"OK   torch {torch.__version__}")
print(f"OK   cuda_available={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit(1)
print(f"OK   gpu {torch.cuda.get_device_name(0)}")
PY
fi

if command -v ffprobe >/dev/null 2>&1; then
  echo "OK   ffprobe $(ffprobe -version 2>/dev/null | head -n1)"
else
  echo "MISS ffprobe"
  fail=1
fi

if command -v ffmpeg >/dev/null 2>&1 && ffmpeg -hide_banner -encoders 2>/dev/null | grep -q 'h264_nvenc'; then
  echo "OK   h264_nvenc"
else
  echo "WARN h264_nvenc unavailable; service can fall back to libx264"
fi

if [[ "$fail" -ne 0 ]]; then
  echo "安装检查失败，请先补齐上述依赖。" >&2
  exit 1
fi

echo "安装检查通过。"
