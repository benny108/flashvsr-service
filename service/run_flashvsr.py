#!/usr/bin/env python3
"""Resident-capable FlashVSR v1.1 Tiny-Long runtime."""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path("/agent-data/flashvsr")
FLASHVSR_ROOT = ROOT / "FlashVSR"
BSA_ROOT = ROOT / "Block-Sparse-Attention"
WANVSR_ROOT = FLASHVSR_ROOT / "examples" / "WanVSR"
for path in (str(FLASHVSR_ROOT), str(BSA_ROOT), str(WANVSR_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

import torch
import numpy as np
from diffsynth import FlashVSRTinyLongPipeline, ModelManager
from infer_flashvsr_v1_1_support import prepare_input_tensor
from utils.TCDecoder import build_tcdecoder
from utils.utils import Causal_LQ4x_Proj

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


def probe_frame_count(path: Path) -> int:
    completed = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True, timeout=120,
    )
    return int(completed.stdout.strip())


def probe_video_info(path: Path) -> dict[str, int]:
    completed = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,nb_frames,avg_frame_rate,r_frame_rate", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    stream = json.loads(completed.stdout)["streams"][0]
    raw_frames = str(stream.get("nb_frames", ""))
    frames = int(raw_frames) if raw_frames.isdigit() else probe_frame_count(path)
    rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "30/1"
    fps = max(1, int(round(float(Fraction(rate)))))
    return {
        "width": int(stream["width"]), "height": int(stream["height"]),
        "frames": frames, "fps": fps,
    }


def scaled_dimensions(width: int, height: int, scale: float) -> tuple[int, int, int, int]:
    scaled_width = int(round(width * scale))
    scaled_height = int(round(height * scale))
    target_width = (scaled_width // 128) * 128
    target_height = (scaled_height // 128) * 128
    if target_width <= 0 or target_height <= 0:
        raise ValueError("scaled resolution is too small")
    return scaled_width, scaled_height, target_width, target_height


def prepare_input_tensor_fast(
    path: Path,
    scale: float,
    info: dict[str, int],
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, int, int, int, int]:
    """Decode and resize with ffmpeg, filling one preallocated BF16 tensor."""
    width, height = info["width"], info["height"]
    original_frames, fps = info["frames"], info["fps"]
    scaled_w, scaled_h, target_w, target_h = scaled_dimensions(width, height, scale)
    padded_frames = original_frames + 4
    while padded_frames % 8 != 1:
        padded_frames += 1
    print(
        f"[{path.name}] Original Resolution: {width}x{height} | "
        f"Original Frames: {original_frames} | FPS: {fps}", flush=True,
    )
    print(
        f"[{path.name}] Scaled (x{scale:.2f}): {scaled_w}x{scaled_h} -> "
        f"Target (128-multiple): {target_w}x{target_h}", flush=True,
    )
    print(f"[{path.name}] Target Frames (8n-3): {padded_frames - 4}", flush=True)

    crop_x = (scaled_w - target_w) // 2
    crop_y = (scaled_h - target_h) // 2
    video_filter = f"scale={scaled_w}:{scaled_h}:flags=bicubic"
    if scaled_w != target_w or scaled_h != target_h:
        video_filter += f",crop={target_w}:{target_h}:{crop_x}:{crop_y}"
    command = [
        "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
        "-vf", video_filter, "-fps_mode", "passthrough",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    video = torch.empty((1, 3, padded_frames, target_h, target_w), dtype=dtype, device="cpu")
    frame_bytes = target_h * target_w * 3
    chunk_frames = max(1, int(os.environ.get("FLASHVSR_PREP_CHUNK", "4")))
    try:
        assert process.stdout is not None
        for start in range(0, original_frames, chunk_frames):
            count = min(chunk_frames, original_frames - start)
            expected = count * frame_bytes
            raw = bytearray(expected)
            view = memoryview(raw)
            offset = 0
            while offset < expected:
                received = process.stdout.readinto(view[offset:])
                if not received:
                    break
                offset += received
            del view
            if offset != expected:
                stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
                raise RuntimeError(f"ffmpeg decoded {offset} of {expected} bytes: {stderr[-1000:]}")
            array = np.frombuffer(raw, dtype=np.uint8).reshape(count, target_h, target_w, 3)
            chunk = torch.from_numpy(array).to(torch.float32).div_(127.5).sub_(1)
            chunk = chunk.permute(3, 0, 1, 2).to(dtype)
            video[0, :, start:start + count].copy_(chunk)
            del chunk, array, raw
        process.stdout.close()
        return_code = process.wait(timeout=60)
        if return_code != 0:
            stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
            raise RuntimeError(f"ffmpeg preprocessor exited with code {return_code}: {stderr[-1000:]}")
    except Exception:
        process.kill()
        process.wait()
        del video
        raise
    video[0, :, original_frames:padded_frames].copy_(
        video[0, :, original_frames - 1:original_frames].expand(
            -1, padded_frames - original_frames, -1, -1
        )
    )
    return video, target_h, target_w, padded_frames, fps


def _encoder_command(save_path: Path, width: int, height: int, fps: int, encoder: str) -> list[str]:
    command = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s:v", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0", "-an",
    ]
    if encoder == "nvenc":
        command += [
            "-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq", "-rc", "vbr",
            "-cq", "17", "-b:v", "0", "-spatial-aq", "1", "-temporal-aq", "1",
            "-pix_fmt", "yuv420p",
        ]
    else:
        command += ["-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p"]
    command += ["-movflags", "+faststart", str(save_path)]
    return command


def _encode_tensor(frames: torch.Tensor, save_path: Path, fps: int, count: int, encoder: str) -> None:
    height, width = int(frames.shape[2]), int(frames.shape[3])
    process = subprocess.Popen(_encoder_command(save_path, width, height, fps, encoder), stdin=subprocess.PIPE)
    chunk_size = max(1, int(os.environ.get("FLASHVSR_ENCODE_CHUNK", "4")))
    try:
        assert process.stdin is not None
        for start in range(0, count, chunk_size):
            end = min(start + chunk_size, count)
            chunk = frames[:, start:end].permute(1, 2, 3, 0).float()
            chunk = chunk.add_(1).mul_(127.5).clamp_(0, 255).to(torch.uint8)
            # Keep the full generated tensor on its current device and move only
            # a few frames at a time to host RAM.  A full 3840x2176/15s tensor is
            # about 18 GiB and previously pushed this 54 GiB host into OOM.
            if chunk.device.type != "cpu":
                chunk = chunk.to("cpu")
            chunk = chunk.contiguous().numpy()
            process.stdin.write(chunk.tobytes())
            del chunk
        process.stdin.close()
        return_code = process.wait()
    except Exception:
        process.kill()
        process.wait()
        raise
    if return_code != 0:
        raise RuntimeError(f"{encoder} encoder exited with code {return_code}")


def save_tensor_video(
    frames: torch.Tensor,
    save_path: Path,
    fps: int,
    max_frames: int,
    preferred_encoder: str = "nvenc",
) -> tuple[int, str]:
    frames = frames.detach()
    count = min(int(frames.shape[1]), int(max_frames))
    encoders = [preferred_encoder]
    if preferred_encoder == "auto":
        encoders = ["nvenc", "libx264"]
    elif preferred_encoder == "nvenc":
        encoders.append("libx264")
    last_error: Exception | None = None
    for encoder in encoders:
        try:
            save_path.unlink(missing_ok=True)
            _encode_tensor(frames, save_path, fps, count, encoder)
            return count, encoder
        except Exception as exc:
            last_error = exc
            print(f"ENCODER_FALLBACK={encoder}: {exc}", flush=True)
    raise RuntimeError(f"video encoding failed: {last_error}")


def init_pipeline(model_dir: Path):
    print(f"GPU={torch.cuda.get_device_name(0)} CUDA={torch.version.cuda}", flush=True)
    manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    manager.load_models([str(model_dir / "diffusion_pytorch_model_streaming_dmd.safetensors")])
    pipe = FlashVSRTinyLongPipeline.from_model_manager(manager, device="cuda")
    pipe.denoising_model().LQ_proj_in = Causal_LQ4x_Proj(
        in_dim=3, out_dim=1536, layer_num=1
    ).to("cuda", dtype=torch.bfloat16)
    pipe.denoising_model().LQ_proj_in.load_state_dict(
        torch.load(model_dir / "LQ_proj_in.ckpt", map_location="cpu"), strict=True
    )
    pipe.denoising_model().LQ_proj_in.to("cuda")
    pipe.TCDecoder = build_tcdecoder(
        new_channels=[512, 256, 128, 128], new_latent_channels=16 + 768
    )
    result = pipe.TCDecoder.load_state_dict(
        torch.load(model_dir / "TCDecoder.ckpt", map_location="cpu"), strict=False
    )
    print(f"TCDecoder={result}", flush=True)
    pipe.to("cuda")
    pipe.enable_vram_management(num_persistent_param_in_dit=None)
    context = torch.load(WANVSR_ROOT / "prompt_tensor" / "posi_prompt.pth", map_location="cpu")
    pipe.init_cross_kv(context_tensor=context)
    pipe.load_models_to_device(["dit", "vae"])
    return pipe


def remux_audio(video_only: Path, source: Path, output: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(video_only), "-i", str(source),
         "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac",
         "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(output)],
        check=True,
    )


def release_host_memory() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


class FlashVSRRuntime:
    """Keeps the model pipeline resident across multiple jobs."""

    def __init__(self, model_dir: Path = ROOT / "models" / "FlashVSR-v1.1") -> None:
        loaded_at = time.monotonic()
        self.model_dir = model_dir.resolve()
        self.pipe = init_pipeline(self.model_dir)
        self.load_seconds = round(time.monotonic() - loaded_at, 3)
        self.jobs_completed = 0
        print(
            "RUNTIME_READY=" + json.dumps({
                "load_seconds": self.load_seconds,
                "resident_torch_mb": round(torch.cuda.memory_allocated() / 1024 / 1024),
            }),
            flush=True,
        )

    def process(
        self,
        source: Path,
        output: Path,
        scale: float,
        sparse_ratio: float = 1.5,
        local_range: int = 9,
        seed: int = 0,
        metadata_path: Path | None = None,
        encoder: str = "nvenc",
    ) -> dict:
        source = source.resolve()
        output = output.resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        if not 1.0 <= scale <= 4.0:
            raise ValueError("scale must be between 1 and 4")
        if encoder not in {"auto", "nvenc", "libx264"}:
            raise ValueError("unsupported encoder")
        output.parent.mkdir(parents=True, exist_ok=True)
        video_only = output.with_suffix(".video-only.mp4")
        total_started = time.monotonic()
        timings: dict[str, float] = {}
        lq_video = generated = None
        try:
            stage = time.monotonic()
            video_info = probe_video_info(source)
            original_frames = video_info["frames"]
            timings["probe"] = round(time.monotonic() - stage, 3)

            torch.cuda.reset_peak_memory_stats()
            stage = time.monotonic()
            preprocessor = "ffmpeg_preallocated"
            if os.environ.get("FLASHVSR_FAST_PREP", "1") == "1":
                try:
                    lq_video, target_h, target_w, frame_count, fps = prepare_input_tensor_fast(
                        source, scale=scale, info=video_info, dtype=torch.bfloat16
                    )
                except Exception as exc:
                    print(f"PREPROCESSOR_FALLBACK={exc}", flush=True)
                    release_host_memory()
                    preprocessor = "official_pil_fallback"
                    lq_video, target_h, target_w, frame_count, fps = prepare_input_tensor(
                        str(source), scale=scale, dtype=torch.bfloat16, device="cuda"
                    )
            else:
                preprocessor = "official_pil"
                lq_video, target_h, target_w, frame_count, fps = prepare_input_tensor(
                    str(source), scale=scale, dtype=torch.bfloat16, device="cuda"
                )
            timings["prepare"] = round(time.monotonic() - stage, 3)
            print(
                f"INPUT={source} TARGET={target_w}x{target_h} FRAMES={frame_count - 4} FPS={fps}",
                flush=True,
            )

            stage = time.monotonic()
            self.pipe.load_models_to_device(["dit", "vae"])
            generated = self.pipe(
                prompt="", negative_prompt="", cfg_scale=1.0, num_inference_steps=1,
                seed=seed, LQ_video=lq_video, num_frames=frame_count,
                height=target_h, width=target_w, is_full_block=False, if_buffer=True,
                topk_ratio=sparse_ratio * 768 * 1280 / (target_h * target_w),
                kv_ratio=3.0, local_range=local_range, color_fix=True,
            )
            torch.cuda.synchronize()
            timings["inference"] = round(time.monotonic() - stage, 3)
            peak_allocated = torch.cuda.max_memory_allocated()

            del lq_video
            lq_video = None
            if hasattr(self.pipe.denoising_model(), "LQ_proj_in"):
                self.pipe.denoising_model().LQ_proj_in.clear_cache()
            self.pipe.TCDecoder.clean_mem()
            # Keep model weights resident but release input and decoder caches
            # before streaming the generated frames to ffmpeg.
            torch.cuda.empty_cache()
            release_host_memory()

            stage = time.monotonic()
            output_frames, used_encoder = save_tensor_video(
                generated, video_only, fps=fps, max_frames=original_frames,
                preferred_encoder=encoder,
            )
            timings["encode"] = round(time.monotonic() - stage, 3)

            del generated
            generated = None
            release_host_memory()
            stage = time.monotonic()
            remux_audio(video_only, source, output)
            timings["audio_remux"] = round(time.monotonic() - stage, 3)
            elapsed = round(time.monotonic() - total_started, 3)
            self.jobs_completed += 1
            result = {
                "status": "completed", "input": str(source), "output": str(output),
                "scale": scale, "width": target_w, "height": target_h,
                "frames": output_frames, "fps": fps, "elapsed_seconds": elapsed,
                "peak_torch_allocated_mb": round(peak_allocated / 1024 / 1024),
                "encoder": used_encoder, "resident": True,
                "preprocessor": preprocessor,
                "engine_load_seconds": self.load_seconds, "timings": timings,
            }
            if metadata_path:
                metadata_path.parent.mkdir(parents=True, exist_ok=True)
                metadata_path.write_text(
                    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            print("RESULT=" + json.dumps(result, ensure_ascii=False), flush=True)
            return result
        finally:
            if lq_video is not None:
                del lq_video
            if generated is not None:
                del generated
            if hasattr(self.pipe.denoising_model(), "LQ_proj_in"):
                self.pipe.denoising_model().LQ_proj_in.clear_cache()
            self.pipe.TCDecoder.clean_mem()
            video_only.unlink(missing_ok=True)
            torch.cuda.empty_cache()
            release_host_memory()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / "FlashVSR-v1.1")
    parser.add_argument("--scale", type=float, default=4.0)
    parser.add_argument("--sparse-ratio", type=float, default=1.5)
    parser.add_argument("--local-range", type=int, default=9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--encoder", choices=("auto", "nvenc", "libx264"), default="nvenc")
    args = parser.parse_args()
    runtime = FlashVSRRuntime(args.model_dir)
    runtime.process(
        args.input, args.output, args.scale, args.sparse_ratio, args.local_range,
        args.seed, args.metadata, args.encoder,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
