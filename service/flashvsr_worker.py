#!/usr/bin/env python3
"""Private, single-GPU FlashVSR worker for the MiniMax H3 frontend."""
from __future__ import annotations

import asyncio
import fcntl
import json
import os
import re
import signal
import subprocess
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path("/agent-data/flashvsr")
INPUT_DIR = ROOT / "inputs"
OUTPUT_DIR = ROOT / "outputs"
JOB_DIR = ROOT / "jobs"
LOG_DIR = ROOT / "logs" / "jobs"
ENGINE = ROOT / "service" / "flashvsr_engine.py"
PYTHON = ROOT / ".venv" / "bin" / "python"
CUDA_ROOT = ROOT / ".venv" / "lib" / "python3.11" / "site-packages" / "nvidia" / "cu13"
GPU_LOCK_PATH = Path(os.environ.get("FLASHVSR_GPU_LOCK", "/run/lock/ltx-h3-gpu.lock"))
H3_QUEUE_URL = os.environ.get("H3_QUEUE_URL", "http://127.0.0.1:18290/v1/r2v/queue")
COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:18189").rstrip("/")
H3_WARMUP_SCRIPT = Path("/agent-data/mimimax-m3/service/h3_fl2va_warmup.py")
H3_PYTHON = Path("/agent-data/mimimax-m3/.venv-cu130/bin/python")
HOST = os.environ.get("FLASHVSR_HOST", "127.0.0.1")
PORT = int(os.environ.get("FLASHVSR_PORT", "18302"))
MAX_QUEUE = 8
HIGH_RES_PIXELS = int(os.environ.get("FLASHVSR_HIGH_RES_PIXELS", "5500000"))
MAX_TARGET_PIXELS = int(os.environ.get("FLASHVSR_MAX_TARGET_PIXELS", "4500000"))
H3_RELEASE_TARGET_MB = int(os.environ.get("FLASHVSR_H3_RELEASE_TARGET_MB", "20000"))
ID_RE = re.compile(r"^[0-9a-f]{32}$")
SOURCE_RE = re.compile(r"^[0-9a-f]{32}\.mp4$")
TERMINAL = {"completed", "failed", "cancelled"}

for directory in (INPUT_DIR, OUTPUT_DIR, JOB_DIR, LOG_DIR, GPU_LOCK_PATH.parent):
    directory.mkdir(parents=True, exist_ok=True)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def sanitize_error(value: str) -> str:
    return re.sub(r"/agent-data/\S+", "[internal]", value)[-5000:]


def video_dimensions(path: Path) -> tuple[int, int]:
    completed = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    width, height = completed.stdout.strip().split("x", 1)
    return int(width), int(height)


def scaled_dimensions(width: int, height: int, scale: float) -> tuple[int, int]:
    target_width = (int(round(width * scale)) // 128) * 128
    target_height = (int(round(height * scale)) // 128) * 128
    if target_width <= 0 or target_height <= 0:
        raise ValueError("scaled resolution is too small")
    return target_width, target_height


def gpu_memory_used_mb() -> int:
    completed = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=used_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    if completed.returncode != 0:
        return 0
    total = 0
    for line in completed.stdout.splitlines():
        try:
            total += int(line.strip())
        except ValueError:
            continue
    return total


def tail_text(path: Path, max_bytes: int = 5000) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes))
            return handle.read().decode("utf-8", errors="replace")[-max_bytes:]
    except OSError:
        return ""


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_file: str = Field(..., min_length=36, max_length=36)
    scale: float = Field(default=2.0, ge=1.0, le=4.0)
    source_provider: Literal["r2v", "fl2va", "upload"]
    source_job_id: str = Field(..., min_length=32, max_length=32)


class EngineClient:
    """Owns one model-resident FlashVSR subprocess."""

    def __init__(self) -> None:
        self.process: asyncio.subprocess.Process | None = None
        self.reader_task: asyncio.Task | None = None
        self.ready = False
        self.load_seconds: float | None = None
        self.pending: dict[str, asyncio.Future] = {}
        self.start_lock = asyncio.Lock()
        self.active_job_id: str | None = None
        self.log_path = ROOT / "logs" / "engine.log"

    def environment(self) -> dict[str, str]:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = f"{ROOT / 'service'}:{ROOT / 'FlashVSR'}:{ROOT / 'Block-Sparse-Attention'}"
        environment["LD_LIBRARY_PATH"] = f"{CUDA_ROOT / 'lib'}:{CUDA_ROOT / 'lib64'}"
        environment["PYTHONUNBUFFERED"] = "1"
        environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        return environment

    async def start(self) -> None:
        async with self.start_lock:
            if self.process and self.process.returncode is None and self.ready:
                return
            await self._stop_unlocked()
            self.ready = False
            self.load_seconds = None
            self.process = await asyncio.create_subprocess_exec(
                str(PYTHON), str(ENGINE),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=self.environment(),
                start_new_session=True,
            )
            ready_future = asyncio.get_running_loop().create_future()
            self.pending["__ready__"] = ready_future
            self.reader_task = asyncio.create_task(self._reader_loop())
            try:
                await asyncio.wait_for(ready_future, timeout=90)
            finally:
                self.pending.pop("__ready__", None)

    async def _reader_loop(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self.log_path.open("a", encoding="utf-8", buffering=1) as log_handle:
                while True:
                    raw = await self.process.stdout.readline()
                    if not raw:
                        break
                    line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                    log_handle.write(line + "\n")
                    if line.startswith("ENGINE_READY="):
                        payload = json.loads(line.removeprefix("ENGINE_READY="))
                        self.ready = True
                        self.load_seconds = float(payload.get("load_seconds", 0))
                        future = self.pending.get("__ready__")
                        if future and not future.done():
                            future.set_result(payload)
                    elif line.startswith("ENGINE_RESULT="):
                        payload = json.loads(line.removeprefix("ENGINE_RESULT="))
                        request_id = str(payload.get("request_id", ""))
                        future = self.pending.get(request_id)
                        if future and not future.done():
                            future.set_result(payload)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            with self.log_path.open("a", encoding="utf-8") as log_handle:
                log_handle.write(f"ENGINE_READER_ERROR={exc}\n")
        finally:
            self.ready = False
            error = RuntimeError("FlashVSR resident engine stopped")
            for future in list(self.pending.values()):
                if not future.done():
                    future.set_exception(error)

    async def run(self, request: dict[str, Any]) -> dict[str, Any]:
        await self.start()
        assert self.process is not None and self.process.stdin is not None
        request_id = str(request["request_id"])
        future = asyncio.get_running_loop().create_future()
        self.pending[request_id] = future
        self.active_job_id = request_id
        try:
            self.process.stdin.write((json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8"))
            await self.process.stdin.drain()
            payload = await future
            if not payload.get("ok"):
                raise RuntimeError(str(payload.get("error") or "FlashVSR resident engine failed"))
            return dict(payload["result"])
        finally:
            self.pending.pop(request_id, None)
            if self.active_job_id == request_id:
                self.active_job_id = None

    async def restart(self) -> None:
        async with self.start_lock:
            await self._stop_unlocked()
        await self.start()

    async def stop(self) -> None:
        async with self.start_lock:
            await self._stop_unlocked()

    async def _stop_unlocked(self) -> None:
        process = self.process
        self.process = None
        self.ready = False
        if process and process.returncode is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(process.wait(), timeout=15)
            except asyncio.TimeoutError:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await process.wait()
        if self.reader_task:
            self.reader_task.cancel()
            try:
                await self.reader_task
            except (asyncio.CancelledError, RuntimeError):
                pass
            self.reader_task = None


class Worker:
    def __init__(self) -> None:
        self.jobs: dict[str, dict[str, Any]] = {}
        self.queue: asyncio.Queue[str] = asyncio.Queue(maxsize=MAX_QUEUE)
        self.engine = EngineClient()
        self.runner_task: asyncio.Task | None = None
        self.load_jobs()

    def load_jobs(self) -> None:
        for path in JOB_DIR.glob("*.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if job.get("status") in {"queued", "running"}:
                job["status"] = "failed"
                job["phase"] = "failed"
                job["finished_at"] = now_iso()
                job["error"] = {"message": "FlashVSR worker restarted before the job completed"}
                atomic_json(path, job)
            job_id = str(job.get("job_id", ""))
            if ID_RE.fullmatch(job_id):
                self.jobs[job_id] = job

    def persist(self, job: dict[str, Any]) -> None:
        atomic_json(JOB_DIR / f"{job['job_id']}.json", job)

    def public(self, job: dict[str, Any]) -> dict[str, Any]:
        payload = dict(job)
        payload.pop("input_path", None)
        payload.pop("output_path", None)
        if isinstance(payload.get("result"), dict):
            payload["result"] = dict(payload["result"])
            payload["result"].pop("input", None)
            payload["result"].pop("output", None)
        if payload.get("status") == "queued":
            queued = [job_id for job_id in list(self.queue._queue) if self.jobs.get(job_id, {}).get("status") == "queued"]
            try:
                payload["queue_position"] = queued.index(job["job_id"]) + 1
            except ValueError:
                payload["queue_position"] = 1
        return payload

    async def start(self) -> None:
        await self.engine.start()
        self.runner_task = asyncio.create_task(self.run_loop())

    async def stop(self) -> None:
        if self.runner_task:
            self.runner_task.cancel()
            try:
                await self.runner_task
            except asyncio.CancelledError:
                pass
        await self.engine.stop()

    async def submit(self, request: JobRequest) -> dict[str, Any]:
        if not SOURCE_RE.fullmatch(request.source_file):
            raise HTTPException(status_code=400, detail={"error": "invalid_source", "message": "invalid source video"})
        if not ID_RE.fullmatch(request.source_job_id):
            raise HTTPException(status_code=400, detail={"error": "invalid_source_job", "message": "invalid source job id"})
        source = (INPUT_DIR / request.source_file).resolve()
        if source.parent != INPUT_DIR.resolve() or not source.is_file():
            raise HTTPException(status_code=404, detail={"error": "source_not_found", "message": "source video not found"})
        width, height = await asyncio.to_thread(video_dimensions, source)
        target_width, target_height = scaled_dimensions(width, height, request.scale)
        target_pixels = target_width * target_height
        if target_pixels > MAX_TARGET_PIXELS:
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "target_too_large",
                    "message": (
                        f"目标分辨率 {target_width}×{target_height} 接近 4K，超过当前 54 GB 主机内存安全范围；"
                        "请选择快速 2K 或极速 1.8K"
                    ),
                },
            )
        if request.scale == 4 and (width > 768 or height > 768):
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "four_x_too_large",
                    "message": "当前常驻 H3 配置下，4× 仅支持输入宽高均不超过 768；该视频请使用 2× FlashVSR",
                },
            )
        active_count = sum(1 for item in self.jobs.values() if item.get("status") not in TERMINAL)
        if active_count >= MAX_QUEUE:
            raise HTTPException(status_code=429, detail={"error": "queue_full", "message": "FlashVSR queue is full"})
        job_id = uuid.uuid4().hex
        output = OUTPUT_DIR / f"{job_id}_flashvsr_{request.scale}x.mp4"
        job = {
            "job_id": job_id,
            "provider": "flashvsr",
            "status": "queued",
            "phase": "waiting",
            "created_at": now_iso(),
            "started_at": None,
            "finished_at": None,
            "source_provider": request.source_provider,
            "source_job_id": request.source_job_id,
            "input_path": str(source),
            "output_path": str(output),
            "request": {
                "scale": request.scale,
                "source_provider": request.source_provider,
                "source_job_id": request.source_job_id,
                "source_width": width,
                "source_height": height,
                "target_width": target_width,
                "target_height": target_height,
                "high_resolution_handoff": target_pixels >= HIGH_RES_PIXELS,
            },
            "result": None,
            "error": None,
        }
        self.jobs[job_id] = job
        self.persist(job)
        await self.queue.put(job_id)
        return self.public(job)

    async def h3_idle(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(H3_QUEUE_URL)
                response.raise_for_status()
                payload = response.json()
            return int(payload.get("active", 0)) == 0 and int(payload.get("queued", 0)) == 0
        except (httpx.HTTPError, ValueError, TypeError):
            return False

    async def release_h3_models(self, job: dict[str, Any]) -> None:
        job["phase"] = "releasing_h3_memory"
        self.persist(job)
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.post(
                f"{COMFY_URL}/free",
                json={"unload_models": True, "free_memory": True},
            )
            response.raise_for_status()
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            used_mb = await asyncio.to_thread(gpu_memory_used_mb)
            if used_mb == 0 or used_mb <= H3_RELEASE_TARGET_MB:
                return
            await asyncio.sleep(1)
        raise RuntimeError("等待 H3 释放显存超时")

    async def restore_h3_models(self, job: dict[str, Any]) -> tuple[bool, str | None]:
        job["phase"] = "restoring_h3"
        self.persist(job)
        environment = os.environ.copy()
        environment["COMFY_URL"] = COMFY_URL
        try:
            process = await asyncio.create_subprocess_exec(
                str(H3_PYTHON),
                str(H3_WARMUP_SCRIPT),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=environment,
            )
            output, _ = await asyncio.wait_for(process.communicate(), timeout=900)
            message = output.decode("utf-8", errors="replace")[-1000:]
            if process.returncode != 0:
                return False, sanitize_error(message or "H3 warmup failed")
            return True, None
        except Exception as exc:
            return False, sanitize_error(str(exc) or type(exc).__name__)

    async def acquire_gpu(self, job: dict[str, Any]):
        handle = open(GPU_LOCK_PATH, "a+", encoding="utf-8")
        job["phase"] = "waiting_for_gpu"
        self.persist(job)
        await asyncio.to_thread(fcntl.flock, handle.fileno(), fcntl.LOCK_EX)
        while job.get("status") != "cancelled" and not await self.h3_idle():
            job["phase"] = "waiting_for_h3"
            self.persist(job)
            await asyncio.sleep(3)
        return handle

    async def run_loop(self) -> None:
        while True:
            job_id = await self.queue.get()
            try:
                job = self.jobs.get(job_id)
                if not job or job.get("status") == "cancelled":
                    continue
                await self.execute(job)
            finally:
                self.queue.task_done()

    async def execute(self, job: dict[str, Any]) -> None:
        lock_handle = None
        log_path = LOG_DIR / f"{job['job_id']}.log"
        metadata_path = OUTPUT_DIR / f"{job['job_id']}.json"
        started = time.monotonic()
        result: dict[str, Any] | None = None
        failure: Exception | None = None
        h3_released = False
        h3_restored = False
        h3_restore_warning: str | None = None
        try:
            lock_handle = await self.acquire_gpu(job)
            if job.get("status") == "cancelled":
                return
            job.update(status="running", phase="preparing", started_at=now_iso(), error=None)
            self.persist(job)
            target_pixels = int(job["request"].get("target_width", 0)) * int(
                job["request"].get("target_height", 0)
            )
            if target_pixels >= HIGH_RES_PIXELS:
                h3_released = True
                await self.release_h3_models(job)
            job.update(status="running", phase="upscaling", error=None)
            self.persist(job)
            log_path.write_text("", encoding="utf-8")
            engine_request = {
                "request_id": job["job_id"],
                "input": job["input_path"],
                "output": job["output_path"],
                "metadata": str(metadata_path),
                "log": str(log_path),
                "scale": job["request"]["scale"],
                "sparse_ratio": 1.5,
                "local_range": 9,
                "seed": 0,
                "encoder": os.environ.get("FLASHVSR_ENCODER", "nvenc"),
            }
            try:
                result = await self.engine.run(engine_request)
            except Exception as exc:
                if "CUDA out of memory" not in str(exc):
                    raise
                job["phase"] = "recovering_vram"
                self.persist(job)
                await self.engine.restart()
                if not h3_released:
                    h3_released = True
                    await self.release_h3_models(job)
                job["phase"] = "upscaling_retry"
                self.persist(job)
                result = await self.engine.run(engine_request)
            if job.get("status") == "cancelled":
                return
            if not Path(job["output_path"]).is_file() or not metadata_path.is_file():
                raise RuntimeError("FlashVSR did not produce a video")
            result.pop("input", None)
            result.pop("output", None)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            failure = exc
        finally:
            if failure is not None and "CUDA out of memory" in str(failure) and not h3_released:
                try:
                    await self.engine.restart()
                except Exception:
                    pass
            if h3_released:
                # A 4K job can leave tens of GiB in CPU/GPU allocators. Recycle
                # the tiny resident engine before loading H3 back, otherwise the
                # 54 GiB host can OOM during the warmup handoff.
                job["phase"] = "recycling_flashvsr"
                self.persist(job)
                try:
                    await self.engine.restart()
                except Exception as exc:
                    h3_restore_warning = sanitize_error(
                        "FlashVSR engine recycle failed: " + (str(exc) or type(exc).__name__)
                    )
                h3_restored, restore_warning = await self.restore_h3_models(job)
                if restore_warning:
                    h3_restore_warning = (
                        f"{h3_restore_warning}; {restore_warning}"
                        if h3_restore_warning else restore_warning
                    )
            if job.get("status") != "cancelled":
                if failure is not None:
                    if "CUDA out of memory" in str(failure):
                        message = "4K 超分显存仍然不足；缓存已自动清理，请改用快速 2K 后重试"
                    else:
                        message = sanitize_error(str(failure) or type(failure).__name__)
                    job.update(
                        status="failed",
                        phase="failed",
                        finished_at=now_iso(),
                        error={"message": message},
                    )
                elif result is not None:
                    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
                    result["h3_temporarily_released"] = h3_released
                    if h3_released:
                        result["h3_restored"] = h3_restored
                        if h3_restore_warning:
                            result["h3_restore_warning"] = h3_restore_warning
                    job.update(
                        status="completed",
                        phase="completed",
                        finished_at=now_iso(),
                        result=result,
                        error=None,
                    )
            if job.get("status") in TERMINAL:
                try:
                    Path(job["input_path"]).unlink(missing_ok=True)
                except OSError:
                    pass
            self.persist(job)
            if lock_handle is not None:
                try:
                    await asyncio.to_thread(fcntl.flock, lock_handle.fileno(), fcntl.LOCK_UN)
                finally:
                    lock_handle.close()

    async def cancel(self, job_id: str) -> dict[str, Any]:
        job = self.jobs[job_id]
        if job.get("status") in TERMINAL:
            return self.public(job)
        previous_phase = job.get("phase")
        job.update(status="cancelled", phase="cancelled", finished_at=now_iso(), error=None)
        self.persist(job)
        if previous_phase != "upscaling":
            try:
                Path(job["input_path"]).unlink(missing_ok=True)
            except OSError:
                pass
        if self.engine.active_job_id == job_id:
            await self.engine.restart()
        return self.public(job)


worker = Worker()


@asynccontextmanager
async def lifespan(_: FastAPI):
    await worker.start()
    yield
    await worker.stop()


app = FastAPI(title="FlashVSR Private Worker", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


def get_job_or_404(job_id: str) -> dict[str, Any]:
    if not ID_RE.fullmatch(job_id) or job_id not in worker.jobs:
        raise HTTPException(status_code=404, detail={"error": "not_found", "message": "FlashVSR job not found"})
    return worker.jobs[job_id]


@app.get("/health")
async def health():
    active = sum(1 for item in worker.jobs.values() if item.get("status") == "running")
    queued = sum(1 for item in worker.jobs.values() if item.get("status") == "queued")
    return {
        "status": "ok", "service": "flashvsr", "model": "FlashVSR-v1.1-Tiny-Long",
        "mode": "resident", "resident": worker.engine.ready,
        "engine_load_seconds": worker.engine.load_seconds,
        "active": active, "queued": queued, "max_queue": MAX_QUEUE,
        "scales": [1.0, 4.0],
        "profiles": ["fast_1.8k", "fast_2k", "quality_2x", "quality_4x"],
    }


@app.post("/jobs", status_code=202)
async def create_job(request: JobRequest):
    return await worker.submit(request)


@app.get("/jobs/{job_id}")
async def get_job(job_id: str):
    return worker.public(get_job_or_404(job_id))


@app.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    get_job_or_404(job_id)
    return await worker.cancel(job_id)


@app.get("/jobs/{job_id}/content")
async def content(job_id: str):
    job = get_job_or_404(job_id)
    if job.get("status") != "completed":
        raise HTTPException(status_code=409, detail={"error": "not_ready", "message": "FlashVSR video is not ready"})
    return FileResponse(job["output_path"], media_type="video/mp4", filename=f"flashvsr_{job_id}.mp4", content_disposition_type="inline")


@app.get("/jobs/{job_id}/download")
async def download(job_id: str):
    job = get_job_or_404(job_id)
    if job.get("status") != "completed":
        raise HTTPException(status_code=409, detail={"error": "not_ready", "message": "FlashVSR video is not ready"})
    return FileResponse(job["output_path"], media_type="video/mp4", filename=f"flashvsr_{job_id}.mp4")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT, workers=1, access_log=False, server_header=False, date_header=False, log_level="warning")
