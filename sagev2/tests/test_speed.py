from __future__ import annotations

import time
from statistics import median

import pytest

torch = pytest.importorskip("torch")

from sagev2.api import sageattn_qk_int4_pv_fp8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_speed_smoke():
    device = torch.device("cuda")
    q = torch.randn(1, 4, 64, 64, device=device, dtype=torch.float16)
    k = torch.randn(1, 2, 64, 64, device=device, dtype=torch.float16)
    v = torch.randn(1, 2, 64, 64, device=device, dtype=torch.float16)

    for _ in range(2):
        _ = sageattn_qk_int4_pv_fp8(q, k, v, backend="reference")
        torch.cuda.synchronize()

    times = []
    for _ in range(5):
        start = time.perf_counter()
        _ = sageattn_qk_int4_pv_fp8(q, k, v, backend="reference")
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)

    assert median(times) > 0.0
