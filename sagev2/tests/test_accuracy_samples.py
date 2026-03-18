from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sagev2.mask import generate_sliding_window_mask
from sagev2.sample_data import export_sample_case


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_file_based_accuracy_roundtrip(tmp_path: Path):
    runner = Path(__file__).resolve().parents[1] / "build" / "sagev2_runner"
    if not runner.exists():
        pytest.skip("sagev2_runner is not built")

    device = torch.device("cuda")
    q = torch.randn(1, 4, 24, 64, device=device, dtype=torch.float16)
    k = torch.randn(1, 2, 24, 64, device=device, dtype=torch.float16)
    v = torch.randn(1, 2, 24, 64, device=device, dtype=torch.float16)
    mask, is_causal = generate_sliding_window_mask(1, 24, 24, 6, device)
    manifest = export_sample_case(tmp_path, q=q, k=k, v=v, startend_row_indices=mask, is_causal=is_causal)

    subprocess.run([str(runner), str(manifest)], check=True, env=os.environ.copy())

    expected_out = torch.frombuffer((tmp_path / "expected_out.bin").read_bytes(), dtype=torch.float16).reshape_as(q.cpu())
    computed_out = torch.frombuffer((tmp_path / "computed_out.bin").read_bytes(), dtype=torch.float16).reshape_as(q.cpu())
    expected_lse = torch.frombuffer((tmp_path / "expected_lse.bin").read_bytes(), dtype=torch.float32).reshape(1, 4, 24)
    computed_lse = torch.frombuffer((tmp_path / "computed_lse.bin").read_bytes(), dtype=torch.float32).reshape(1, 4, 24)

    torch.testing.assert_close(computed_out, expected_out, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(computed_lse, expected_lse, atol=5e-2, rtol=5e-2)
