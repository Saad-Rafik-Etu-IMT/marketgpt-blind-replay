"""Measurements from the running local host. Optional CUDA runtime is probed on request."""

import os
import platform
from importlib.util import find_spec

from src.config import get_settings


def capacity():
    settings = get_settings()
    cpus = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1
    )
    return {
        "os": platform.system(),
        "python": platform.python_version(),
        "logical_cpus": cpus,
        "threads_per_worker": min(cpus, settings.worker_threads),
        "worker_limit": min(
            settings.max_workers, max(1, cpus // settings.worker_threads)
        ),
    }


def capabilities():
    devices = []
    error = None
    if find_spec("torch"):
        try:
            import torch

            for index in range(torch.cuda.device_count()):
                free, total = torch.cuda.mem_get_info(index)
                devices.append(
                    {
                        "device": f"cuda:{index}",
                        "name": torch.cuda.get_device_name(index),
                        "free_mib": free // 2**20,
                        "total_mib": total // 2**20,
                    }
                )
        except (ImportError, OSError, RuntimeError) as exc:
            error = str(exc)
    return {**capacity(), "cuda_devices": devices, "probe_error": error}
