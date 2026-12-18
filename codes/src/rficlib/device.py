"""Choose the compute device on shared GPU nodes.

Maxwell GPU nodes can be shared, so ``cuda:0`` may already be full when a job starts.
:func:`pick_device` queries ``nvidia-smi`` (no CUDA context is created on the GPUs) and returns
the visible GPU with the most free memory. GPUs are matched to torch indices by UUID, so
``CUDA_VISIBLE_DEVICES`` and ``CUDA_DEVICE_ORDER`` are respected.
"""

import shutil
import subprocess
import warnings
from dataclasses import dataclass

import torch

_QUERY = "uuid,memory.free,memory.total,utilization.gpu"


@dataclass(frozen=True)
class GpuStatus:
    """Occupancy of one GPU as reported by ``nvidia-smi``."""

    uuid: str
    free_mib: float
    total_mib: float
    utilization_pct: float


def parse_nvidia_smi(text: str) -> list[GpuStatus]:
    """Parse ``nvidia-smi --query-gpu=uuid,memory.free,memory.total,utilization.gpu``.

    Parameters
    ----------
    text : str
        Output with ``--format=csv,noheader,nounits``.

    Returns
    -------
    list of GpuStatus
        One entry per line; unknown values (``[N/A]``) become NaN.
    """

    def number(s: str) -> float:
        try:
            return float(s)
        except ValueError:
            return float("nan")

    stats = []
    for line in text.strip().splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) != 4:
            continue
        uuid, free, total, util = fields
        stats.append(GpuStatus(uuid, number(free), number(total), number(util)))
    return stats


def least_used_index(stats: list[GpuStatus | None]) -> int:
    """Return the index of the GPU with the most free memory (ties: lower utilization).

    Parameters
    ----------
    stats : list of GpuStatus or None
        Status per torch device index; ``None`` or NaN memory means unknown and ranks last.

    Returns
    -------
    int
        Position in ``stats``; 0 if nothing is known.
    """

    def key(i: int) -> tuple[float, float]:
        s = stats[i]
        if s is None or s.free_mib != s.free_mib:  # NaN check
            return (float("-inf"), float("-inf"))
        util = s.utilization_pct if s.utilization_pct == s.utilization_pct else 100.0
        return (s.free_mib, -util)

    return max(range(len(stats)), key=key) if stats else 0


def gpu_status() -> list[GpuStatus | None]:
    """Return the ``nvidia-smi`` status of every GPU visible to torch, in torch index order.

    Returns
    -------
    list of GpuStatus or None
        ``None`` for a device that could not be matched (for example a MIG slice).
        Empty if CUDA is unavailable or ``nvidia-smi`` fails.
    """
    if not torch.cuda.is_available() or shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    by_uuid = {s.uuid.removeprefix("GPU-"): s for s in parse_nvidia_smi(out)}
    return [
        by_uuid.get(str(torch.cuda.get_device_properties(i).uuid))
        for i in range(torch.cuda.device_count())
    ]


def pick_device(verbose: bool = True) -> torch.device:
    """Return the least occupied GPU, or the CPU if CUDA is unavailable.

    The chosen GPU also becomes the current CUDA device, so plain ``"cuda"`` and calls such as
    ``torch.cuda.max_memory_allocated()`` refer to it. The choice is a snapshot at call time:
    other users can still allocate memory later.

    Parameters
    ----------
    verbose : bool
        Print the free memory of every visible GPU and the choice.

    Returns
    -------
    torch.device
        ``cuda:<index>`` or ``cpu``.
    """
    if not torch.cuda.is_available():
        return torch.device("cpu")
    stats = gpu_status()
    if not any(stats):
        warnings.warn("nvidia-smi unavailable; using the current CUDA device.", stacklevel=2)
        index = torch.cuda.current_device()
    else:
        index = least_used_index(stats)
    if verbose:
        for i, s in enumerate(stats):
            mark = "*" if i == index else " "
            if s is None:
                print(f"{mark} cuda:{i}  status unknown")
            else:
                free_gib, total_gib = s.free_mib / 1024, s.total_mib / 1024
                print(
                    f"{mark} cuda:{i}  {free_gib:6.1f} / {total_gib:5.1f} GiB free, "
                    f"{s.utilization_pct:3.0f} % busy"
                )
    torch.cuda.set_device(index)
    return torch.device("cuda", index)
