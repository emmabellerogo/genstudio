"""The Streamlit page with a faked API and database (streamlit.testing, no browser)."""
from __future__ import annotations

import base64
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from streamlit.testing.v1 import AppTest

UI = Path(__file__).resolve().parent.parent / "ui"
sys.path.append(str(UI))

import audit_store  # noqa: E402

# A real 1x1 PNG: st.image decodes what it is given.
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGNgAAAAAgABSK+kcQAAAABJRU5ErkJggg=="
)
B64 = base64.b64encode(PNG).decode()
SAMPLE_ID = "123e4567-e89b-12d3-a456-426614174000"
TABS = [
    "Concepts", "Sample from VAE", "Sample from DDPM", "Reconstruct", "Evaluation", "Sample Audit",
    "Provenance & Model Card",
]
NOT_EVALUATED = {"status": "not evaluated"}


def fake_sample(index, seed):
    return {"sample_id": f"id-{index}", "index": index, "seed": seed, "image_png": B64,
            "sha256": hashlib.sha256(PNG).hexdigest(), "z": [float(seed)] * 20}


class FakeApi:
    def __init__(self, monkeypatch):
        self.calls = []
        monkeypatch.setattr(requests, "request", self)

    def __call__(self, method, url, json=None, **kwargs):
        path = url.removeprefix("https://api.example.test")
        self.calls.append((method, path, json))
        if path == "/metrics":
            run = lambda i, family: {
                "run_id": i, "model_family": family, "configured_for_serving": True,
                "fid": NOT_EVALUATED, "inception_score": NOT_EVALUATED, "evaluation": None,
                "evaluation_history": [],
            }
            body = {"runs": [run(1, "vae"), run(2, "ddpm")], "history_available": True,
                    "comparison": {"comparable": False, "reason": "no stored evaluation"},
                    "dataset_card": {"name": "MNIST"}, "limitations": ["a limitation"]}
        else:
            n = json.get("batch_size") or json.get("interpolate", {}).get("steps", 1)
            body = {
                "model_family": "ddpm" if path == "/sample_ddpm" else "vae", "run_id": 1,
                "checkpoint_sha256": "a" * 64, "key_id": "ed25519:x", "settings": {},
                "samples": [fake_sample(i, json.get("seed", 0) + i) for i in range(n)],
            }
        return SimpleNamespace(status_code=200, headers={}, json=lambda: body)


class FakeQuery:
    def __init__(self, rows):
        self.rows = rows

    def select(self, *a, **k):
        return self

    order = range = limit = select

    def eq(self, column, value):
        return FakeQuery([r for r in self.rows if r.get(column) == value])

    def execute(self):
        return SimpleNamespace(data=self.rows, count=len(self.rows))


@pytest.fixture
def app():
    at = AppTest.from_file(str(UI / "app.py"), default_timeout=60)
    at.secrets["API_URL"] = "https://api.example.test"
    at.secrets["SUPABASE_URL"] = "https://db.example.test"
    at.secrets["SUPABASE_ANON_KEY"] = "sb_publishable_test"
    return at


def texts(elements):
    return " ".join(str(e.value) for e in elements)


def test_exactly_seven_tabs_and_no_requests_on_load(app, monkeypatch):
    api = FakeApi(monkeypatch)
    app.run()
    assert not app.exception
    assert [t.label for t in app.tabs] == TABS
    assert api.calls == []


def test_vae_samples_then_interpolation_uses_their_latents(app, monkeypatch):
    api = FakeApi(monkeypatch)
    app.run()
    app.button(key="vae_go").click().run()
    app.button(key="interp_go").click().run()
    assert not app.exception
    assert [c[1] for c in api.calls] == ["/sample_vae", "/sample_vae"]
    assert api.calls[1][2]["interpolate"] == {"z_start": [0.0] * 20, "z_end": [1.0] * 20, "steps": 8}


def test_over_budget_ddpm_cannot_be_sent(app, monkeypatch):
    FakeApi(monkeypatch)
    app.run()
    app.radio(key="ddpm_sampler").set_value("ddpm").run()
    app.number_input(key="ddpm_batch").set_value(5).run()
    assert app.button(key="ddpm_go").disabled
    assert "exceeds" in texts(app.warning)


def test_missing_trajectory_shows_no_animation(app, monkeypatch):
    api = FakeApi(monkeypatch)
    app.run()
    app.checkbox(key="ddpm_animate").check().run()
    app.button(key="ddpm_go").click().run()
    assert not app.exception
    assert api.calls[0][2]["trajectory_frames"] == 10 and api.calls[0][2]["batch_size"] == 1
    assert "No animation is shown" in texts(app.warning)


def test_unevaluated_metrics_are_reported_as_such(app, monkeypatch):
    api = FakeApi(monkeypatch)
    app.run()
    app.button(key="metrics_go").click().run()
    app.button(key="gallery_go").click().run()
    assert not app.exception
    assert "not evaluated" in texts(app.markdown) and "Do not compare" in texts(app.warning)
    assert [c[1] for c in api.calls] == ["/metrics", "/sample_vae", "/sample_ddpm"]
    assert not any("/evaluations" in c[1] for c in api.calls)


def test_audit_lists_and_drills_into_a_manifest_without_claiming_verification(app, monkeypatch):
    FakeApi(monkeypatch)
    sample = {"id": SAMPLE_ID, "run_id": 1, "sample_hash": "h", "generation_seed": 3,
              "denoising_steps_or_latent_summary": {"kind": "vae"}, "thumbnail_b64": B64,
              "created_at": "2026-01-01T00:00:00+00:00"}
    tables = {
        "samples": [sample],
        "provenance_manifests": [{"sample_id": SAMPLE_ID, "signed_manifest_json": {"signature": "s"},
                                  "signature_alg": "Ed25519"}],
        "runs": [{"id": 1, "model_family": "vae"}],
    }
    monkeypatch.setattr(audit_store, "create_client",
                        lambda url, key, **_: SimpleNamespace(table=lambda name: FakeQuery(tables[name])))
    app.run()
    app.button(key="audit_load").click().run()
    app.button(key=f"open_{SAMPLE_ID}").click().run()
    assert not app.exception
    assert "NOT verified" in texts(app.warning) and not app.success
    app.text_input(key="audit_lookup").set_value("00000000-0000-0000-0000-000000000000")
    app.button(key="audit_lookup_go").click().run()
    assert "No sample has the id" in texts(app.error)


def test_matching_trajectory_is_shown_with_its_caveat(app, monkeypatch):
    api = FakeApi(monkeypatch)

    def with_frames(method, url, json=None, **kwargs):
        response = api(method, url, json=json, **kwargs)
        frame = {"x_t_png": B64, "x0_pred_png": B64}
        body = response.json()
        body["samples"][0]["trajectory"] = [{"timestep": 999, **frame}, {"timestep": "final", **frame}]
        return SimpleNamespace(status_code=200, headers={}, json=lambda: body)

    monkeypatch.setattr(requests, "request", with_frames)
    app.run()
    app.checkbox(key="ddpm_animate").check().run()
    app.button(key="ddpm_go").click().run()
    assert not app.exception
    assert "NOT signed or stored" in texts(app.caption)
    assert "No animation" not in texts(app.warning)


def test_stored_metrics_show_intervals_conditions_and_history(app, monkeypatch):
    summary = {
        "recorded_at": "2026-01-01", "canonical": True, "fid": 12.5, "inception_score": 2.0,
        "n_generated": 10000, "n_reference": 10000, "sampler": {"label": "test sampler"},
        "protocol": {}, "environment": {},
    }
    run = {
        "run_id": 1, "model_family": "vae", "configured_for_serving": True, "created_at": "x",
        "fid": {"status": "evaluated", "value": 12.5, "ci_low": None, "ci_high": None,
                "ci_unavailable_reason": "not requested"},
        "inception_score": {"status": "evaluated", "value": 2.0, "ci_low": 1.9, "ci_high": 2.1,
                            "split_std": 0.05},
        "evaluation": summary, "evaluation_history": [summary],
    }
    body = {"runs": [run], "history_available": True, "comparison": {"comparable": False, "reason": "r"},
            "dataset_card": {}, "limitations": []}
    monkeypatch.setattr(requests, "request",
                        lambda *a, **k: SimpleNamespace(status_code=200, headers={}, json=lambda: body))
    app.run()
    app.button(key="metrics_go").click().run()
    assert not app.exception
    shown = texts(app.markdown)
    assert "interval unavailable: not requested" in shown
    assert "95% interval [1.9000, 2.1000]" in shown and "not a confidence interval" in shown
    assert "10000 generated vs 10000 reference" in shown
