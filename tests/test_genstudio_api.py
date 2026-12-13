"""GenStudio endpoints with tiny untrained models and no real database.

``api.db`` / ``api.main`` are imported only inside fixtures: importing them loads
``.env``, and at collection time that would un-skip the live Supabase tests.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json

import pytest
from cryptography.hazmat.primitives.serialization import load_pem_public_key
from PIL import Image

from api import model_registry
from api.provenance import verify_envelope
from api.sample_log import get_sample_audit, verify_sample_audit
from tests.genstudio_fakes import FakeSupabase, write_run_dirs

ENV_NAMES = (
    "SUPABASE_URL", "SUPABASE_SERVICE_KEY", "PROVENANCE_PRIVATE_KEY", "PROVENANCE_PRIVATE_KEY_FILE",
    "GENSTUDIO_MAX_BATCH", "GENSTUDIO_MAX_DDPM_STEPS", "GENSTUDIO_MAX_CONCURRENT",
)


@pytest.fixture
def env(monkeypatch, tmp_path):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from fastapi.testclient import TestClient

    from api import db, genstudio
    from api.main import app
    from api.register_models import build_registration, register

    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    ).decode()
    monkeypatch.setenv("PROVENANCE_PRIVATE_KEY", pem)

    fake = FakeSupabase()
    monkeypatch.setattr(db, "get_client", lambda: fake)
    paths = write_run_dirs(tmp_path)
    run_ids = {}
    for family, path in paths.items():
        run_ids[family], _ = register(build_registration(family, path), db)
        monkeypatch.setenv(f"GENSTUDIO_{family.upper()}_CHECKPOINT", str(path))
        monkeypatch.setenv(f"GENSTUDIO_{family.upper()}_RUN_ID", str(run_ids[family]))

    model_registry.clear_cache()
    monkeypatch.setattr(genstudio, "_slots", None)

    class Env:
        pass

    e = Env()
    e.fake, e.paths, e.run_ids, e.public_key, e.db = fake, paths, run_ids, key.public_key(), db
    e.private_body = pem.splitlines()[1]
    with TestClient(app, raise_server_exceptions=False) as client:
        e.client = client
        yield e
    model_registry.clear_cache()


def _ok(response):
    assert response.status_code == 200, response.text
    return response.json()


def _image(sample) -> bytes:
    return base64.b64decode(sample["image_png"])


def _error(response, status, code):
    assert response.status_code == status, response.text
    assert response.json()["detail"]["code"] == code, response.text
    return response.json()["detail"]


def _assert_audited(env, body):
    for sample in body["samples"]:
        png = _image(sample)
        with Image.open(io.BytesIO(png)) as image:
            assert (image.format, image.mode, image.size) == ("PNG", "L", (28, 28))
        assert sample["sha256"] == hashlib.sha256(png).hexdigest()
        envelope = _ok(env.client.get(sample["provenance_url"]))
        verified = verify_envelope(envelope, env.public_key, png)
        manifest = verified.manifest
        assert manifest.run_id == body["run_id"] and manifest.seed == sample["seed"]
        assert manifest.model.checkpoint_sha256 == body["checkpoint_sha256"]
        assert (manifest.generation.batch_size, manifest.generation.batch_index) == (1, 0)
        verify_sample_audit(get_sample_audit(sample["sample_id"], env.fake), env.public_key, png)


# ------------------------------------------------------------------------- VAE
def test_vae_shape_signature_and_hash(env):
    body = _ok(env.client.post("/sample_vae", json={"batch_size": 3, "seed": 10}))
    assert [s["seed"] for s in body["samples"]] == [10, 11, 12]
    assert len({s["sample_id"] for s in body["samples"]}) == 3
    assert all(len(s["z"]) == 4 for s in body["samples"])
    assert body["checkpoint_sha256"] == hashlib.sha256(env.paths["vae"].read_bytes()).hexdigest()
    _assert_audited(env, body)


def test_vae_sample_reproduces_alone_and_from_its_latent(env):
    third = _ok(env.client.post("/sample_vae", json={"batch_size": 3, "seed": 10}))["samples"][2]
    alone = _ok(env.client.post("/sample_vae", json={"seed": 12}))["samples"][0]
    supplied = _ok(env.client.post("/sample_vae", json={"latents": [third["z"]]}))
    assert _image(third) == _image(alone) == _image(supplied["samples"][0])
    assert supplied["settings"]["latent_source"] == "supplied"
    _assert_audited(env, supplied)


def test_vae_interpolation_hits_both_endpoints(env):
    a, b = [1.0, 0.0, -1.0, 2.0], [-2.0, 1.0, 0.5, 0.0]
    body = _ok(env.client.post("/sample_vae", json={"interpolate": {"z_start": a, "z_end": b, "steps": 5}}))
    assert [body["samples"][0]["z"], body["samples"][-1]["z"]] == [a, b]
    assert body["samples"][2]["z"] == [(x + y) / 2 for x, y in zip(a, b)]
    _assert_audited(env, body)


# ------------------------------------------------------------------------ DDPM
def test_ddpm_is_deterministic_for_a_fixed_seed(env):
    for sampler in ({"sampler": "ddpm"}, {"sampler": "ddim", "steps": 5}, {"sampler": "ddim", "steps": 5, "eta": 0.5}):
        request = {"seed": 7, "batch_size": 2, **sampler}
        first, again = (_ok(env.client.post("/sample_ddpm", json=request)) for _ in range(2))
        assert [_image(s) for s in first["samples"]] == [_image(s) for s in again["samples"]]
        assert first["samples"][0]["sample_id"] != again["samples"][0]["sample_id"]
        alone = _ok(env.client.post("/sample_ddpm", json={**request, "seed": 8, "batch_size": 1}))
        assert _image(alone["samples"][0]) == _image(first["samples"][1])
        other = _ok(env.client.post("/sample_ddpm", json={**request, "seed": 100}))
        assert _image(other["samples"][0]) != _image(first["samples"][0])
        _assert_audited(env, first)


def test_ddpm_labels_and_exact_settings(env):
    def generation(**request):
        body = _ok(env.client.post("/sample_ddpm", json=request))
        return env.client.get(body["samples"][0]["provenance_url"]).json()["payload"]["generation"]

    full = generation(sampler="ddpm")
    assert (full["sampler"], full["steps"], full["eta"], full["weights"]) == ("ddpm_ancestral", 20, "1.0", "ema")
    short = generation(steps=4)
    assert (short["sampler"], short["eta"], short["timesteps"][0], len(short["timesteps"])) == ("ddim", "0.0", 19, 4)
    assert generation(steps=4, weights="raw", clip_x0=False)["weights"] == "raw"


def test_ddpm_uses_ema_weights_by_default(env):
    one = {"seed": 1, "steps": 4}
    default, ema, raw = (
        _ok(env.client.post("/sample_ddpm", json={**one, **w}))["samples"][0]
        for w in ({}, {"weights": "ema"}, {"weights": "raw"})
    )
    assert _image(default) == _image(ema) != _image(raw)


@pytest.mark.parametrize(
    "path,request_body",
    [
        ("/sample_vae", {"batch_size": 0}),
        ("/sample_vae", {"batch_size": 100000}),
        ("/sample_vae", {"seed": -1}),
        ("/sample_vae", {"seed": 2**32}),
        ("/sample_vae", {"seed": 2**32 - 1, "batch_size": 2}),
        ("/sample_vae", {"batchsize": 2}),
        ("/sample_vae", {"latents": [[0, 0, 0]]}),
        ("/sample_vae", {"latents": [[0, 0, 0, 1e9]]}),
        ("/sample_vae", {"latents": []}),
        ("/sample_vae", {"latents": [[0, 0, 0, 0]], "seed": 1}),
        ("/sample_vae", {"interpolate": {"z_start": [0], "z_end": [1], "steps": 3}}),
        ("/sample_ddpm", {"steps": 21}),
        ("/sample_ddpm", {"steps": 0}),
        ("/sample_ddpm", {"eta": 1.5}),
        ("/sample_ddpm", {"sampler": "ddpm", "steps": 5}),
        ("/sample_ddpm", {"sampler": "ddim", "steps": 20, "eta": 1}),
        ("/sample_ddpm", {"sampler": "euler"}),
    ],
)
def test_invalid_requests_are_rejected_and_log_nothing(env, path, request_body):
    response = env.client.post(path, json=request_body)
    assert response.status_code == 422, response.text
    assert env.fake.tables["samples"] == []


def test_non_finite_latent_is_a_422_not_a_crash(env):
    response = env.client.post(
        "/sample_vae", content='{"latents": [[NaN, 0, 0, Infinity]]}', headers={"content-type": "application/json"}
    )
    assert response.status_code == 422, response.text


def test_configured_limits(env, monkeypatch):
    monkeypatch.setenv("GENSTUDIO_MAX_BATCH", "2")
    monkeypatch.setenv("GENSTUDIO_MAX_DDPM_STEPS", "10")
    _error(env.client.post("/sample_vae", json={"batch_size": 3}), 422, "batch_too_large")
    _error(env.client.post("/sample_ddpm", json={"batch_size": 2, "steps": 6}), 422, "step_budget_exceeded")
    _ok(env.client.post("/sample_ddpm", json={"batch_size": 2, "steps": 5}))


def test_busy_server_returns_429(env):
    from api import genstudio

    with genstudio.compute_slot():
        response = env.client.post("/sample_vae", json={})
    _error(response, 429, "busy")
    assert response.headers["retry-after"] == "5"
    _ok(env.client.post("/sample_vae", json={}))  # the slot was released


# -------------------------------------------------------------- reconstruction
def _upload(size=(40, 30), fmt="PNG", mode="L", color=200) -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, size, color).save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_reconstruction_stores_only_the_input_hash(env, fmt):
    data = _upload(fmt=fmt)
    headers = {"content-type": f"image/{fmt.lower()}"}
    body = _ok(env.client.post("/reconstruct_vae", content=data, headers=headers))
    again = _ok(env.client.post("/reconstruct_vae", content=data, headers=headers))
    assert body == again  # posterior mean: deterministic
    assert body["input_sha256"] == hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(base64.b64decode(body["reconstruction_png"]))) as image:
        assert image.size == (28, 28)
    assert body["output_persisted"] is False
    stored = env.fake.tables["reconstruction_inputs"][0]
    assert set(stored) == {"id", "input_sha256", "created_at"}
    assert env.fake.tables["samples"] == env.fake.tables["provenance_manifests"] == []


def test_preprocessing_rules():
    from api.sampling import preprocess_upload

    white = preprocess_upload(_upload((40, 20), color=255), invert=False)
    assert white.shape == (1, 1, 28, 28)
    assert white[0, 0, 14, 14] == 1 and white[0, 0, 0, 0] == 0  # padded with black, not stretched
    assert preprocess_upload(_upload((28, 28), color=255), invert=True).max() == 0
    clear = _upload((28, 28), mode="RGBA", color=(0, 0, 0, 0))
    assert preprocess_upload(clear, invert=False).max() == 0
    assert preprocess_upload(clear, invert=True).max() == 0  # transparency is background either way


def test_reconstruction_upload_limits(env):
    png = {"content-type": "image/png"}

    def post(data, headers=png):
        return env.client.post("/reconstruct_vae", content=data, headers=headers)

    _error(post(_upload(), {"content-type": "text/plain"}), 415, "unsupported_media_type")
    _error(post(b"0" * (1024 * 1024 + 1)), 413, "upload_too_large")
    _error(post(iter([b"0" * 600_000, b"0" * 600_000])), 413, "upload_too_large")  # no Content-Length
    for bad in (b"", b"not an image", _upload((2000, 30)), _upload((4, 4)), _upload(fmt="GIF"), _upload()[:40]):
        _error(post(bad), 422, "invalid_image")
    assert env.fake.tables["reconstruction_inputs"] == []


# ------------------------------------------------- models, signing, readiness
def test_model_is_verified_against_its_run(env, monkeypatch):
    run = next(r for r in env.fake.tables["runs"] if r["id"] == env.run_ids["vae"])
    original = dict(run["hyperparameters"])
    for change in ({"checkpoint_sha256": "0" * 64}, {"dataset": "fashion"}):
        run["hyperparameters"] = {**original, **change}
        model_registry.clear_cache()
        _error(env.client.post("/sample_vae", json={}), 503, "model_verification_failed")
    run["hyperparameters"] = original
    monkeypatch.setenv("GENSTUDIO_VAE_RUN_ID", str(env.run_ids["ddpm"]))
    _error(env.client.post("/sample_vae", json={}), 503, "model_verification_failed")
    monkeypatch.setenv("GENSTUDIO_VAE_RUN_ID", "999")
    _error(env.client.post("/sample_vae", json={}), 503, "model_verification_failed")
    assert env.fake.tables["samples"] == []


def test_missing_configuration_and_checkpoint_are_sanitized(env, monkeypatch, tmp_path):
    monkeypatch.delenv("GENSTUDIO_VAE_CHECKPOINT")
    _error(env.client.post("/sample_vae", json={}), 503, "model_not_configured")
    monkeypatch.setenv("GENSTUDIO_VAE_CHECKPOINT", str(tmp_path / "gone.pt"))
    detail = _error(env.client.post("/sample_vae", json={}), 503, "checkpoint_unavailable")
    assert str(tmp_path) not in json.dumps(detail)


def test_models_load_once_and_liveness_loads_none(env, monkeypatch):
    loads = []
    real = model_registry._build
    monkeypatch.setattr(model_registry, "_build", lambda f, d: loads.append(f) or real(f, d))
    assert env.client.get("/healthz").status_code == 200 and loads == []
    for _ in range(3):
        _ok(env.client.post("/sample_vae", json={}))
    assert loads == ["vae"]
    assert _ok(env.client.get("/readyz"))["ready"] is True
    for _ in range(3):
        _ok(env.client.post("/sample_ddpm", json={"steps": 2}))
        _ok(env.client.post("/sample_vae", json={}))
    assert loads == ["vae", "ddpm"]


@pytest.mark.parametrize("family,path", [("vae", "/sample_vae"), ("ddpm", "/sample_ddpm")])
def test_a_replaced_checkpoint_file_is_rejected_before_loading(env, monkeypatch, family, path):
    env.paths[family].write_bytes(env.paths[family].read_bytes() + b"x")
    monkeypatch.setattr(model_registry, "_build", lambda *a: pytest.fail("deserialised an unverified file"))
    detail = _error(env.client.post(path, json={}), 503, "model_verification_failed")
    assert "SHA-256" in detail["message"] and env.fake.tables["samples"] == []


def test_upload_bytes_are_not_written_logged_or_echoed(env, monkeypatch, caplog):
    import builtins
    import os
    import tempfile

    buffer = io.BytesIO()
    Image.frombytes("L", (64, 64), os.urandom(64 * 64)).save(buffer, format="PNG")
    data = buffer.getvalue()
    headers = {"content-type": "image/png"}
    _ok(env.client.post("/sample_vae", json={}))  # load the model before watching files
    before = {name: len(rows) for name, rows in env.fake.tables.items()}
    writes, real_open = [], builtins.open

    def watching_open(file, mode="r", *args, **kwargs):
        if set(mode) & set("wax+"):
            writes.append(file)
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", watching_open)
    monkeypatch.setattr(io, "open", watching_open)
    for name in ("mkstemp", "TemporaryFile", "NamedTemporaryFile", "SpooledTemporaryFile"):
        monkeypatch.setattr(tempfile, name, lambda *a, **k: pytest.fail("temporary file used"))
    with caplog.at_level("DEBUG"):
        good = env.client.post("/reconstruct_vae", content=data, headers=headers)
        bad = env.client.post("/reconstruct_vae", content=data[:500], headers=headers)
    _ok(good), _error(bad, 422, "invalid_image")
    assert writes == []
    changed = {n for n, rows in env.fake.tables.items() if len(rows) != before[n]}
    assert changed == {"reconstruction_inputs"}
    seen = json.dumps(env.fake.tables) + good.text + bad.text + caplog.text
    for piece in (data[100:160], data[:500][-60:]):
        for form in (base64.b64encode(piece[:48]).decode(), piece.hex(), repr(piece)[2:-1]):
            assert form not in seen


def test_missing_signing_key_stores_nothing(env, monkeypatch):
    monkeypatch.delenv("PROVENANCE_PRIVATE_KEY")
    for path in ("/sample_vae", "/sample_ddpm"):
        _error(env.client.post(path, json={}), 503, "signing_unavailable")
    _error(env.client.get("/public-key"), 503, "signing_unavailable")
    ready = env.client.get("/readyz")
    assert ready.status_code == 503 and ready.json()["components"]["signing"] == "signing_unavailable"
    assert env.fake.tables["samples"] == []


# -------------------------------------------------------------------- failures
def test_partial_batch_failure_is_reported_honestly(env):
    env.fake.rpc_failures = {3: "down", 4: "down"}  # third image, and its retry
    response = env.client.post("/sample_vae", json={"batch_size": 4})
    detail = _error(response, 503, "audit_logging_failed")
    stored = [s["id"] for s in env.fake.tables["samples"]]
    assert detail["committed_sample_ids"] == stored and len(stored) == 2
    assert detail["failed_index"] == 2 and detail["unconfirmed_sample_id"] not in stored
    assert "image_png" not in response.text and "not atomic" in detail["message"]


def test_a_lost_reply_is_retried_with_the_same_record(env):
    env.fake.rpc_failures = {1: "lost_reply"}
    body = _ok(env.client.post("/sample_vae", json={}))
    assert [s["id"] for s in env.fake.tables["samples"]] == [body["samples"][0]["sample_id"]]


@pytest.fixture
def outage(env, monkeypatch):
    """The real supabase client pointed at a closed local port."""
    from supabase import create_client

    client = create_client("http://127.0.0.1:9", "secret.service.key")

    def start():
        monkeypatch.setattr(env.db, "get_client", lambda: client)
        return env

    return start


def test_outage_before_a_model_is_loaded(outage):
    env = outage()
    for path in ("/sample_vae", "/sample_ddpm"):
        _error(env.client.post(path, json={}), 503, "database_unavailable")
    ready = env.client.get("/readyz")
    assert ready.status_code == 503 and ready.json()["components"]["database"] == "database_unavailable"
    live = env.client.get("/healthz")
    assert live.status_code == 200 and live.json()["status"] == "degraded"


def test_outage_after_a_model_is_cached(env, outage):
    _ok(env.client.post("/sample_vae", json={}))
    outage()
    upload = env.client.post("/reconstruct_vae", content=_upload(), headers={"content-type": "image/png"})
    responses = [
        env.client.post("/sample_vae", json={"batch_size": 2}),
        upload,
        env.client.get("/samples"),
        env.client.get("/metrics"),
        env.client.get("/provenance/00000000-0000-0000-0000-000000000000"),
    ]
    codes = ["audit_logging_failed"] + ["database_unavailable"] * 4
    for response, code in zip(responses, codes):
        _error(response, 503, code)
        for leak in ("127.0.0.1", "secret.service.key", "Traceback", "image_png", "reconstruction_png"):
            assert leak not in response.text


# ----------------------------------------------------------------------- reads
def test_samples_are_paginated_and_joined(env):
    made = _ok(env.client.post("/sample_vae", json={"batch_size": 3}))["samples"]
    first = _ok(env.client.get("/samples", params={"limit": 2}))
    second = _ok(env.client.get("/samples", params={"limit": 2, "offset": 2}))
    assert (first["total"], len(first["items"]), len(second["items"])) == (3, 2, 1)
    items = first["items"] + second["items"]
    assert {i["sample_id"] for i in items} == {s["sample_id"] for s in made}
    item = items[0]
    assert item["run"]["model_family"] == "vae" and item["manifest"]["signature_alg"] == "Ed25519"
    with Image.open(io.BytesIO(base64.b64decode(item["thumbnail_b64"]))) as thumbnail:
        assert max(thumbnail.size) <= 14
    for bad in ({"limit": 0}, {"limit": 101}, {"offset": -1}):
        assert env.client.get("/samples", params=bad).status_code == 422


def test_unknown_and_malformed_sample_ids(env):
    _error(env.client.get("/provenance/00000000-0000-0000-0000-000000000000"), 404, "sample_not_found")
    assert env.client.get("/provenance/nope").status_code == 422


def test_public_key_is_public_only(env):
    body = _ok(env.client.get("/public-key"))
    discovered = load_pem_public_key(body["public_key_pem"].encode())
    sample = _ok(env.client.post("/sample_vae", json={}))
    envelope = _ok(env.client.get(sample["samples"][0]["provenance_url"]))
    assert verify_envelope(envelope, discovered).key_id == body["key_id"] == sample["key_id"]
    everything = json.dumps([body, sample, envelope, env.client.get("/samples").json()])
    assert "PRIVATE" not in everything and env.private_body not in everything


def test_metrics_never_invent_values(env):
    runs = _ok(env.client.get("/metrics"))["runs"]
    assert {r["model_family"] for r in runs} == {"vae", "ddpm"}
    for run in runs:
        assert {k: v for k, v in run["fid"].items() if v is not None} == {"status": "not evaluated"}
        assert run["inception_score"]["status"] == "not evaluated"
        assert run["dataset"]["name"] == "mnist" and run["configured_for_serving"] is True
    env.fake.tables["runs"][0].update(fid=12.5)
    measured = [r for r in _ok(env.client.get("/metrics"))["runs"] if r["fid"]["status"] == "evaluated"]
    assert [r["fid"]["value"] for r in measured] == [12.5]


def test_runs_endpoints_accept_genstudio_and_legacy_rows(env):
    legacy = env.fake.add_run(
        dataset_id=1, lr=0.001, batch_size=64, epochs=2, recon_loss=1.0, kl=0.5, elbo=-1.5
    )
    rows = _ok(env.client.get("/runs"))
    assert len(rows) == 3
    assert next(r for r in rows if r["id"] == legacy["id"])["model_family"] is None
    genstudio_row = _ok(env.client.get(f"/runs/{env.run_ids['ddpm']}"))
    assert genstudio_row["elbo"] is None and genstudio_row["model_family"] == "ddpm"


def test_no_http_route_registers_or_trains_mnist_models(env):
    writes = {r.path for r in env.client.app.routes if "POST" in getattr(r, "methods", ())}
    assert writes == {
        "/datasets", "/train", "/generate", "/reconstruct", "/interpolate", "/latent_scatter",  # legacy
        "/sample_vae", "/sample_ddpm", "/reconstruct_vae",
        "/evaluations", "/evaluations/{job_id}/persist",  # operator token; disabled by default
    }


def test_offset_past_the_end_is_an_empty_page_not_an_outage(env, monkeypatch):
    from tests.genstudio_fakes import ApiError, _Query

    _ok(env.client.post("/sample_vae", json={}))
    real = _Query.execute

    def postgrest_like(query):
        if query.window and query.window[0] >= len(env.fake.tables[query.name]):
            raise ApiError("PGRST103")
        return real(query)

    monkeypatch.setattr(_Query, "execute", postgrest_like)
    page = _ok(env.client.get("/samples", params={"offset": 50}))
    assert page["items"] == [] and page["total"] == 1


# ------------------------------------------------- legacy writes, gateway errors
@pytest.mark.parametrize("value", [None, "", "false", "0", "yes please"])
def test_legacy_writes_are_blocked_by_default(env, monkeypatch, value):
    from api import main

    if value is None:
        monkeypatch.delenv("GENSTUDIO_ENABLE_LEGACY_WRITES", raising=False)
    else:
        monkeypatch.setenv("GENSTUDIO_ENABLE_LEGACY_WRITES", value)
    monkeypatch.setattr(main, "train_vae", lambda **k: pytest.fail("trained"))
    for name in ("insert_dataset", "get_dataset", "insert_run"):
        monkeypatch.setattr(env.db, name, lambda *a, **k: pytest.fail("touched the database"))
    for path, body in (("/datasets", {"name": "x"}), ("/train", {"dataset_id": 1}), ("/train", {})):
        _error(env.client.post(path, json=body), 403, "legacy_writes_disabled")
    assert env.fake.tables["datasets"] == []


def test_legacy_writes_can_be_enabled_explicitly(env, monkeypatch):
    monkeypatch.setenv("GENSTUDIO_ENABLE_LEGACY_WRITES", "true")
    assert env.client.post("/train", json={"dataset_id": 99}).status_code == 404  # reached the handler


def test_ordinary_tests_cannot_reach_the_network():
    import socket

    with pytest.raises(RuntimeError, match="blocked"):
        socket.create_connection(("192.0.2.1", 443), timeout=0.1)


@pytest.fixture
def gateway_503(env, monkeypatch):
    """A real HTTP server answering like a failing gateway: 503 with an HTML body."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from supabase import create_client

    class Handler(BaseHTTPRequestHandler):
        def _fail(self):
            self.rfile.read(int(self.headers.get("content-length") or 0))
            body = b"<html>internal-host-10.0.0.7 upstream secret-trace</html>"
            self.send_response(503)
            self.send_header("content-type", "text/html")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = _fail

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = create_client(f"http://127.0.0.1:{server.server_address[1]}", "secret.service.key")

    def start():
        monkeypatch.setattr(env.db, "get_client", lambda: client)

    yield start
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("failure", ["outage", "gateway_503"])
def test_every_read_and_write_route_gives_a_sanitized_503(env, request, failure):
    _ok(env.client.post("/sample_vae", json={}))
    start = request.getfixturevalue(failure)
    start()
    cases = [
        (env.client.post("/sample_vae", json={}), "audit_logging_failed"),
        (env.client.post("/sample_ddpm", json={}), "database_unavailable"),
        (env.client.get("/samples"), "database_unavailable"),
        (env.client.get("/metrics"), "database_unavailable"),
        (env.client.get("/provenance/00000000-0000-0000-0000-000000000000"), "database_unavailable"),
        (env.client.get("/runs"), "database_unavailable"),
        (env.client.get("/runs/1"), "database_unavailable"),
    ]
    for response, code in cases:
        _error(response, 503, code)
        for leak in ("127.0.0.1", "secret", "internal-host", "<html>", "Traceback"):
            assert leak not in response.text


def test_end_to_end_checks_pass_against_the_fake_backend(env):
    """Keeps the logic of tests/test_live_e2e.py working without running it live."""
    from tests.e2e_checks import run_e2e_checks

    expected = {
        f: (env.run_ids[f], hashlib.sha256(env.paths[f].read_bytes()).hexdigest()) for f in ("vae", "ddpm")
    }
    assert len(run_e2e_checks(env.client, env.public_key, expected, env.fake)) == 4


@pytest.fixture
def denied(env, monkeypatch):
    """SELECT on the named tables fails as Postgres does without the privilege."""
    from tests.genstudio_fakes import ApiError, _Query

    real = _Query.execute

    def deny(*tables):
        def execute(query):
            if query.name in tables:
                error = ApiError("42501")
                error.args = ("secret-bearing detail",)
                raise error
            return real(query)

        monkeypatch.setattr(_Query, "execute", execute)

    return deny


def test_readiness_does_not_depend_on_the_template_datasets_table(env, denied):
    denied("datasets")
    assert _ok(env.client.get("/readyz"))["components"]["database"] == "ok"
    assert _ok(env.client.get("/healthz"))["supabase"] is True


@pytest.mark.parametrize("table", ["runs", "samples", "provenance_manifests", "reconstruction_inputs"])
def test_readiness_fails_when_a_required_table_is_unreadable(env, denied, caplog, table):
    _ok(env.client.get("/readyz"))  # models cached, so only the table check can fail
    denied(table)
    response = env.client.get("/readyz")
    assert response.status_code == 503
    assert response.json()["components"] == {
        "database": "database_unavailable", "signing": "ok", "vae": "ok", "ddpm": "ok",
    }
    assert f"table={table} error=ApiError code=42501" in caplog.text
    for leak in (table, "42501", "secret-bearing"):
        assert leak not in response.text
    assert "secret-bearing" not in caplog.text
    assert env.client.get("/healthz").status_code == 200  # still alive
