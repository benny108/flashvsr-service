#!/usr/bin/env python3
"""Persistent stdin/stdout engine for FlashVSR jobs."""
from __future__ import annotations

import contextlib
import json
import os
import sys
import traceback
from pathlib import Path

from run_flashvsr import FlashVSRRuntime, ROOT

INPUT_DIR = (ROOT / "inputs").resolve()
OUTPUT_DIR = (ROOT / "outputs").resolve()
LOG_DIR = (ROOT / "logs" / "jobs").resolve()


def child_of(path: Path, parent: Path) -> Path:
    resolved = path.resolve()
    if resolved.parent != parent:
        raise ValueError("path is outside the allowed directory")
    return resolved


def emit(prefix: str, payload: dict) -> None:
    print(prefix + json.dumps(payload, ensure_ascii=False), flush=True)


def main() -> int:
    runtime = FlashVSRRuntime()
    emit("ENGINE_READY=", {
        "pid": os.getpid(),
        "load_seconds": runtime.load_seconds,
        "resident": True,
    })
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        request_id = "unknown"
        log_path: Path | None = None
        try:
            request = json.loads(raw)
            request_id = str(request["request_id"])
            source = child_of(Path(request["input"]), INPUT_DIR)
            output = child_of(Path(request["output"]), OUTPUT_DIR)
            metadata = child_of(Path(request["metadata"]), OUTPUT_DIR)
            log_path = child_of(Path(request["log"]), LOG_DIR)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8", buffering=1) as log_handle:
                with contextlib.redirect_stdout(log_handle), contextlib.redirect_stderr(log_handle):
                    result = runtime.process(
                        source=source,
                        output=output,
                        scale=float(request["scale"]),
                        sparse_ratio=float(request.get("sparse_ratio", 1.5)),
                        local_range=int(request.get("local_range", 9)),
                        seed=int(request.get("seed", 0)),
                        metadata_path=metadata,
                        encoder=str(request.get("encoder", "nvenc")),
                    )
            emit("ENGINE_RESULT=", {"request_id": request_id, "ok": True, "result": result})
        except Exception as exc:
            detail = traceback.format_exc()
            if log_path is not None:
                try:
                    with log_path.open("a", encoding="utf-8") as log_handle:
                        log_handle.write(detail + "\n")
                except OSError:
                    pass
            emit("ENGINE_RESULT=", {
                "request_id": request_id,
                "ok": False,
                "error": str(exc) or type(exc).__name__,
            })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
