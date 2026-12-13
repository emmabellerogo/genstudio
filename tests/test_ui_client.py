"""UI logic without a network: API client, audit reads and manifest checking."""
from __future__ import annotations

import base64
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

sys.path.append(str(Path(__file__).resolve().parent.parent / "ui"))

import api_client  # noqa: E402
import audit_store  # noqa: E402
from animation import animation_html  # noqa: E402
from api_client import ApiFailure  # noqa: E402
from manifest_check import FAILED, NOT_CHECKED, VERIFIED, check_manifest  # noqa: E402

PNG = api_client.PNG_MAGIC + b"final"
OTHER = api_client.PNG_MAGIC + b"noisy"
B64 = base64.b64encode(PNG).decode()
B64_OTHER = base64.b64encode(OTHER).decode()
BASE = "https://api.example.test"


class Response:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}

    def json(self):
        if self._body is None:
            raise ValueError("not json")
        return self._body


def answer(monkeypatch, outcome):
    calls = []

    def request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(requests, "request", request)
    return calls


def sample_body(**extra):
    sample = {"sample_id": "s", "index": 0, "seed": 3, "image_png": B64,
              "sha256": hashlib.sha256(PNG).hexdigest(), **extra}
    return {"samples": [sample]}


def test_payloads_respect_the_server_contract():
    args = dict(steps=50, eta=0.0, seed=1, batch_size=4, clip_x0=True, weights="ema")
    ancestral = api_client.ddpm_payload(sampler="ddpm", **args)
    assert "steps" not in ancestral and "eta" not in ancestral and "trajectory_frames" not in ancestral
    assert api_client.ddpm_problem(ancestral) is None
    assert "exceeds" in api_client.ddpm_problem({**ancestral, "batch_size": 5})
    ddim = api_client.ddpm_payload(sampler="ddim", trajectory_frames=10, **args)
    assert ddim["trajectory_frames"] == 10
    assert "batch size 1" in api_client.ddpm_problem(ddim)
    assert api_client.ddpm_problem({**ddim, "batch_size": 1}) is None
    assert "DDPM" in api_client.ddpm_problem({**ddim, "batch_size": 1, "steps": 1000, "eta": 1.0})


def test_sampling_posts_once_and_checks_the_image_hash(monkeypatch):
    calls = answer(monkeypatch, Response(body=sample_body()))
    assert api_client.sample_vae(BASE, {"seed": 3})["samples"][0]["png"] == PNG
    assert len(calls) == 1 and calls[0][:2] == ("POST", BASE + "/sample_vae")
    answer(monkeypatch, Response(body=sample_body(sha256="0" * 64)))
    with pytest.raises(ApiFailure, match="SHA-256"):
        api_client.sample_vae(BASE, {})
    answer(monkeypatch, Response(body={"samples": []}))
    with pytest.raises(ApiFailure, match="no samples"):
        api_client.sample_vae(BASE, {})


@pytest.mark.parametrize("outcome, expected", [
    (Response(429, {"detail": {"code": "busy", "message": "m"}}, {"Retry-After": "5"}), "about 5 s"),
    (Response(422, {"detail": [{"loc": ["body", "steps"], "msg": "too big"}]}), "steps: too big"),
    (Response(503, {"detail": {"code": "model_not_configured", "message": "m"}}), "no model configured"),
    (Response(502), "waking"),
    (requests.ReadTimeout(), "may still finish"),
    (requests.ConnectTimeout(), "not sent"),
    (requests.ConnectionError("secret-url"), "could not be reached"),
])
def test_failures_are_clear_and_never_retried(monkeypatch, outcome, expected):
    calls = answer(monkeypatch, outcome)
    with pytest.raises(ApiFailure) as caught:
        api_client.sample_ddpm(BASE, {})
    assert expected in caught.value.message and "secret-url" not in caught.value.message
    assert len(calls) == 1


def test_partial_audit_failure_keeps_the_ids(monkeypatch):
    detail = {"code": "audit_logging_failed", "message": "m", "committed_sample_ids": ["a"],
              "failed_index": 1, "unconfirmed_sample_id": "b"}
    answer(monkeypatch, Response(503, {"detail": detail}))
    with pytest.raises(ApiFailure) as caught:
        api_client.sample_vae(BASE, {})
    assert caught.value.details["committed_sample_ids"] == ["a"]


def test_not_ready_is_a_readable_answer(monkeypatch):
    body = {"ready": False, "components": {"database": "database_unavailable"}}
    answer(monkeypatch, Response(503, body))
    assert api_client.readiness(BASE) == body
    with pytest.raises(ApiFailure, match="not configured"):
        api_client.health("")


def trajectory(last_x0=B64):
    frame = lambda t, x0: {"timestep": t, "x_t_png": B64_OTHER, "x0_pred_png": x0}
    return [frame(999, B64_OTHER), frame(0, B64_OTHER), frame("final", last_x0)]


def test_trajectory_must_belong_to_the_signed_image():
    frames = api_client.check_trajectory({"image_png": B64, "trajectory": trajectory()})
    assert "const frames = [{" in animation_html(frames)
    for bad in (None, [], trajectory(B64_OTHER), trajectory()[::-1], trajectory()[:-1],
                [{"timestep": "<script>", "x_t_png": B64, "x0_pred_png": B64}] * 2):
        with pytest.raises(ApiFailure, match="No animation"):
            api_client.check_trajectory({"image_png": B64, "trajectory": bad})


def test_upload_checks_and_raw_body(monkeypatch):
    for data in (b"GIF89a", api_client.PNG_MAGIC + bytes(api_client.MAX_UPLOAD_BYTES)):
        with pytest.raises(ApiFailure):
            api_client.upload_content_type(data)
    assert api_client.upload_content_type(b"\xff\xd8\xff\xe0") == "image/jpeg"
    body = {"input_sha256": hashlib.sha256(PNG).hexdigest(), "recon_mse": 0.01, "reconstruction_png": B64_OTHER}
    calls = answer(monkeypatch, Response(body=body))
    assert api_client.reconstruct(BASE, PNG, True)["png"] == OTHER
    sent = calls[0][2]
    assert sent["data"] == PNG and sent["params"] == {"invert": "true"}
    assert sent["headers"] == {"Content-Type": "image/png"}


def jwt(role):
    part = base64.urlsafe_b64encode(json.dumps({"role": role}).encode()).decode().rstrip("=")
    return f"eyJh.{part}.sig"


def test_only_an_anon_key_is_accepted():
    audit_store.check_anon_key(jwt("anon"))
    audit_store.check_anon_key("sb_publishable_abc")
    for key in (jwt("service_role"), "sb_secret_abc"):
        with pytest.raises(audit_store.AuditError):
            audit_store.check_anon_key(key)


def test_list_samples_reports_failures_without_details():
    class Broken:
        def table(self, name):
            raise RuntimeError("https://private.example")

    with pytest.raises(audit_store.AuditError) as caught:
        audit_store.list_samples(Broken(), 10, 0)
    assert "private" not in str(caught.value)
    with pytest.raises(audit_store.AuditError, match="UUID"):
        audit_store.get_sample(SimpleNamespace(), "not-an-id")


@pytest.fixture(scope="module")
def signed():
    """A record signed with a throwaway key, laid out as the database returns it."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    from api import provenance

    def pem(key):
        return key.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo).decode()

    key = Ed25519PrivateKey.generate()
    envelope = provenance.sign_manifest(
        provenance.build_payload(
            sample_id="123e4567-e89b-12d3-a456-426614174000", run_id=1, checkpoint_sha256="a" * 64,
            dataset="mnist", seed=3, png_bytes=PNG, thumbnail_png=OTHER,
            generation=provenance.vae_settings(latent_dim=20, torch_version="x"),
        ),
        provenance.Signer(key),
    )
    payload = envelope["payload"]
    audit = {
        "sample": {
            "id": payload["sample_id"], "run_id": 1, "sample_hash": payload["image"]["sha256"],
            "generation_seed": 3, "denoising_steps_or_latent_summary": payload["generation"],
            "thumbnail_b64": B64_OTHER,
        },
        "manifest": {"sample_id": payload["sample_id"], "signed_manifest_json": envelope,
                     "signature_alg": "Ed25519"},
    }
    return audit, pem(key), pem(Ed25519PrivateKey.generate())


def test_manifest_is_verified_only_with_the_trusted_key(signed):
    audit, trusted, stranger = signed
    assert check_manifest(audit, trusted)[0] == VERIFIED
    assert check_manifest(audit, stranger)[0] == FAILED
    assert check_manifest(audit, "")[0] == NOT_CHECKED
    assert check_manifest(audit, "garbage")[0] == NOT_CHECKED
    assert check_manifest({**audit, "manifest": None}, trusted)[0] == FAILED
    edited = {**audit, "sample": {**audit["sample"], "generation_seed": 4}}
    status, message = check_manifest(edited, trusted)
    assert status == FAILED and "seed" in message
