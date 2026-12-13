"""Supabase round-trip test.

Inserts a fixture dataset, trains against it, and confirms a run row was written.
Opt-in: it WRITES permanent rows, so having credentials is not enough. Run it
against a real (throwaway) project with:

    GENSTUDIO_LIVE_ROUNDTRIP=1 SUPABASE_URL=... SUPABASE_SERVICE_KEY=... \
        pytest tests/test_supabase_roundtrip.py
"""
from __future__ import annotations

import os

import pytest

from tests.conftest import has_supabase_creds

pytestmark = pytest.mark.skipif(
    os.environ.get("GENSTUDIO_LIVE_ROUNDTRIP") != "1" or not has_supabase_creds(),
    reason="Opt-in: set GENSTUDIO_LIVE_ROUNDTRIP=1 with Supabase credentials (writes to it).",
)


def test_dataset_train_run_roundtrip(monkeypatch):
    monkeypatch.setenv("GENSTUDIO_ENABLE_LEGACY_WRITES", "true")
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as c:
        ds = c.post(
            "/datasets", json={"name": "roundtrip", "n_rows": 600, "noise": 0.1}
        ).json()
        resp = c.post(
            "/train",
            json={"dataset_id": ds["id"], "lr": 0.001, "batch_size": 64, "epochs": 10},
        )
        assert resp.status_code == 200
        run_id = resp.json()["run_id"]

        got = c.get(f"/runs/{run_id}")
        assert got.status_code == 200
        assert got.json()["dataset_id"] == ds["id"]
