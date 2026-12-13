"""Opt-in: REAL torch-fidelity FID/IS on a fixed synthetic fixture.

    GENSTUDIO_LIVE_FIDELITY=1 python -m pytest tests/test_live_fidelity.py -v

Needs the pinned weights (``python -m api.evaluate download-weights``). It checks
that the metric pipeline gives the same numbers on another machine. The fixture is
random noise: these values say nothing about the MNIST models.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("GENSTUDIO_LIVE_FIDELITY") != "1", reason="set GENSTUDIO_LIVE_FIDELITY=1 to run"
)
EXPECTED = Path(__file__).parent / "fixtures" / "fidelity_expected.json"
N = 32


def fixture_images(seed: int, scale: float) -> torch.Tensor:
    blocks = torch.rand(N, 1, 7, 7, generator=torch.Generator().manual_seed(seed)) * scale
    return blocks.repeat_interleave(4, 2).repeat_interleave(4, 3)


def measure() -> dict:
    from api import evaluation

    extractor = evaluation.load_extractor("cpu")
    a, b = (evaluation.to_uint8_rgb(fixture_images(*args)) for args in ((1, 1.0), (2, 0.6)))
    pool_a, logits_a = evaluation.extract_features(extractor, a, 16, "cpu", lambda: None)
    pool_b, _ = evaluation.extract_features(extractor, b, 16, "cpu", lambda: None)
    return {
        "fid": evaluation.compute_fid(pool_a, pool_b),
        "isc": evaluation.compute_isc(logits_a, splits=2)[0],
    }


def test_fixture_metrics_match_the_recorded_values():
    expected, measured = json.loads(EXPECTED.read_text()), measure()
    # loose enough for another BLAS: these covariances are rank-deficient
    assert measured["fid"] == pytest.approx(expected["fid"], rel=1e-2)
    assert measured["isc"] == pytest.approx(expected["isc"], rel=1e-3)
