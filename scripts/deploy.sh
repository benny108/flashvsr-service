#!/usr/bin/env bash
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  echo "请使用 root 执行：bash scripts/deploy.sh" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FLASHVSR_ROOT="${FLASHVSR_ROOT:-/agent-data/flashvsr}"
SERVICE_ROOT="${FLASHVSR_ROOT}/service"
UNIT_PATH="/etc/systemd/system/flashvsr-worker.service"

install -d "${SERVICE_ROOT}" "${FLASHVSR_ROOT}/inputs" "${FLASHVSR_ROOT}/outputs" "${FLASHVSR_ROOT}/jobs" "${FLASHVSR_ROOT}/logs/jobs"
install -m 0644 "${REPO_ROOT}/service/flashvsr_worker.py" "${SERVICE_ROOT}/flashvsr_worker.py"
install -m 0644 "${REPO_ROOT}/service/flashvsr_engine.py" "${SERVICE_ROOT}/flashvsr_engine.py"
install -m 0755 "${REPO_ROOT}/service/run_flashvsr.py" "${SERVICE_ROOT}/run_flashvsr.py"
install -m 0644 "${REPO_ROOT}/service/requirements.flashvsr-runtime.txt" "${SERVICE_ROOT}/requirements.flashvsr-runtime.txt"
install -m 0644 "${REPO_ROOT}/deployment/flashvsr-worker.service.example" "${UNIT_PATH}"

systemctl daemon-reload
systemctl enable flashvsr-worker.service
systemctl restart flashvsr-worker.service

printf '\nFlashVSR worker 已部署：%s\n' "${FLASHVSR_ROOT}"
systemctl --no-pager --full status flashvsr-worker.service || true
printf '\nHealth:\n'
curl -fsS http://127.0.0.1:18302/health || true
printf '\n'
