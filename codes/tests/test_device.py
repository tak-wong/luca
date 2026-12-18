import math

import torch

from rficlib.device import GpuStatus, least_used_index, parse_nvidia_smi, pick_device

SMI = """GPU-aaaa, 1000, 81920, 90
GPU-bbbb, 60000, 81920, 10
GPU-cccc, [N/A], 81920, [N/A]
"""


def test_parse_nvidia_smi():
    stats = parse_nvidia_smi(SMI)
    assert [s.uuid for s in stats] == ["GPU-aaaa", "GPU-bbbb", "GPU-cccc"]
    assert stats[1].free_mib == 60000 and stats[1].utilization_pct == 10
    assert math.isnan(stats[2].free_mib)


def test_least_used_index_prefers_free_memory():
    stats = parse_nvidia_smi(SMI)
    assert least_used_index(stats) == 1
    assert least_used_index([None, *stats]) == 2


def test_least_used_index_ties_on_utilization():
    stats = [GpuStatus("a", 500, 1000, 80), GpuStatus("b", 500, 1000, 5)]
    assert least_used_index(stats) == 1


def test_least_used_index_empty():
    assert least_used_index([]) == 0
    assert least_used_index([None, None]) == 0


def test_pick_device_runs():
    device = pick_device(verbose=False)
    assert device.type == ("cuda" if torch.cuda.is_available() else "cpu")
