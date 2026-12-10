"""Runtime facts: library versions, lockfile reference, and the ROCm GPU check."""

from __future__ import annotations

import hashlib
import platform
from pathlib import Path

import torch
import transformers

from .schemas import DeviceInfo, GpuMemory, RuntimeVersions

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCKFILE = PROJECT_ROOT / "requirements.lock"


DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4}
#: Extra VRAM beyond the weights: KV cache, activations, allocator slack.
VRAM_OVERHEAD_BYTES = 2 * 2**30
VRAM_WEIGHT_FACTOR = 1.15


def vram_needed(parameters: int, dtype: str) -> int:
    """GPU memory to load ``parameters`` weights in ``dtype`` and generate with them (the loader enforces this)."""
    return int(parameters * DTYPE_BYTES[dtype] * VRAM_WEIGHT_FACTOR) + VRAM_OVERHEAD_BYTES


class GpuUnavailable(RuntimeError):
    """No usable ROCm GPU. The message is written to be shown to the user as-is."""


def runtime_versions(lockfile: Path | None = LOCKFILE) -> RuntimeVersions:
    lock_path: str | None = None
    lock_sha: str | None = None
    if lockfile is not None and lockfile.is_file():
        lock_path = str(lockfile)
        lock_sha = hashlib.sha256(lockfile.read_bytes()).hexdigest()
    return RuntimeVersions(
        python=platform.python_version(),
        torch=torch.__version__,
        hip=getattr(torch.version, "hip", None),
        transformers=transformers.__version__,
        lockfile=lock_path,
        lockfile_sha256=lock_sha,
    )


def check_gpu(min_free_bytes: int = 0, device_index: int = 0) -> DeviceInfo:
    """Return the GPU's identity and VRAM, or raise :class:`GpuUnavailable` with a next step."""
    if getattr(torch.version, "hip", None) is None:
        raise GpuUnavailable(
            f"The installed PyTorch ({torch.__version__}) is not a ROCm build, so AMD GPUs cannot be used. "
            "Install the ROCm build of PyTorch (see README, 'ROCm PyTorch') and restart."
        )
    if not torch.cuda.is_available():
        raise GpuUnavailable(
            "PyTorch (ROCm) cannot see a GPU. Check that `rocm-smi` lists your device, that your user is in "
            "the `render` and `video` groups, and that HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES are not "
            "hiding it. Refusal Behavior Lab requires a ROCm GPU and does not run on CPU."
        )
    try:
        free, total = torch.cuda.mem_get_info(device_index)
        props = torch.cuda.get_device_properties(device_index)
    except Exception as exc:  # pragma: no cover - driver specific
        raise GpuUnavailable(f"The GPU was found but could not be queried: {exc}") from exc
    if free < min_free_bytes:
        raise GpuUnavailable(
            f"Only {free / 2**30:.1f} GiB of GPU memory is free but about {min_free_bytes / 2**30:.1f} GiB "
            "is needed for this model (weights plus activation and generation overhead). Close other "
            "GPU programs or choose a smaller model."
        )
    return DeviceInfo(
        device=f"cuda:{device_index}",
        name=props.name,
        total_vram_bytes=int(total),
        free_vram_bytes=int(free),
        gcn_arch=getattr(props, "gcnArchName", None),
    )


def gpu_memory(device_index: int = 0) -> GpuMemory | None:
    """The GPU's memory right now, or ``None`` without a usable ROCm GPU. Never raises (it runs on the heartbeat thread)."""
    if getattr(torch.version, "hip", None) is None or not torch.cuda.is_available():
        return None
    try:
        free, total = torch.cuda.mem_get_info(device_index)
        return GpuMemory(name=torch.cuda.get_device_properties(device_index).name, total_bytes=int(total), free_bytes=int(free),
                         held_by_worker_bytes=int(torch.cuda.memory_reserved(device_index)))
    except Exception:  # pragma: no cover - driver specific
        return None


def cpu_device_info() -> DeviceInfo:
    """Device record for fixture/unit-test adapters that run on CPU. Never used by the app."""
    return DeviceInfo(device="cpu", name="cpu", total_vram_bytes=0, free_vram_bytes=0)
