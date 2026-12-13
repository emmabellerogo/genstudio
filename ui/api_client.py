"""HTTP and response-checking logic for the GenStudio API. No Streamlit here.

Nothing is retried: every sampling or reconstruction POST creates database
records, so repeating one is always the user's decision.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
from typing import Any, Optional

import requests

# Server defaults (api/genstudio.py). A deployment may set lower ones; its 422 is shown.
MAX_BATCH = 64
STEP_BUDGET = 4000
TRAIN_STEPS = 1000
MAX_SEED = 2**32 - 1
LATENT_DIM = 20
MAX_UPLOAD_BYTES = 1024 * 1024
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

CONNECT_TIMEOUT = 15
READ_TIMEOUT = 90  # covers a free-tier cold start (about a minute)
SAMPLE_TIMEOUT = 600

MAYBE_RECORDED = (
    " The server may still finish this request and store records. Check Sample Audit before "
    "trying again; nothing is retried automatically."
)
HINTS = {
    "busy": "Another generation is running.",
    "audit_logging_failed": "No images were returned.",
    "database_unavailable": "The database is unreachable; try again later.",
    "signing_unavailable": "The server has no usable signing key.",
    "model_not_configured": "The server has no model configured.",
    "checkpoint_unavailable": "The model checkpoint is not available on the server.",
    "model_verification_failed": "The checkpoint does not match its registered run.",
    "step_budget_exceeded": "Lower the batch size or the step count.",
    "batch_too_large": "Lower the batch size.",
}


class ApiFailure(Exception):
    """A request that produced no usable result. ``message`` is safe to display."""

    def __init__(self, message: str, status: Optional[int] = None, code: Optional[str] = None,
                 details: Optional[dict] = None):
        super().__init__(message)
        self.message, self.status, self.code = message, status, code
        self.details = details or {}


def _error_from(response, is_post: bool) -> ApiFailure:
    status = response.status_code
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        detail = None
    if isinstance(detail, dict):
        code = str(detail.get("code", ""))
        parts = [HINTS.get(code, ""), str(detail.get("message", ""))]
        message = f"HTTP {status} {code}: " + " ".join(p for p in parts if p)
        retry_after = response.headers.get("Retry-After")
        if status == 429 and retry_after:
            message += f" Wait about {retry_after} s, then press the button again."
        return ApiFailure(message, status, code, detail)
    if isinstance(detail, list):
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e.get('loc', []) if p != 'body')}: {e.get('msg', '')}"
            for e in detail if isinstance(e, dict)
        )
        return ApiFailure(f"HTTP {status}: the request was rejected. {problems}", status, "validation")
    message = f"HTTP {status}: the API did not return a usable response."
    if status in (502, 503, 504):
        message += " It may be waking up or restarting; use 'Check / wake API' in the sidebar."
    if is_post and status >= 500:
        message += MAYBE_RECORDED
    return ApiFailure(message, status)


def _request(method: str, base_url: str, path: str, *, timeout: float = READ_TIMEOUT,
             accept: tuple = (200,), **kwargs) -> dict:
    if not base_url:
        raise ApiFailure("API_URL is not configured (see ui/.streamlit/secrets.toml.example).")
    is_post = method == "POST"
    try:
        response = requests.request(
            method, base_url.rstrip("/") + path, timeout=(CONNECT_TIMEOUT, timeout), **kwargs
        )
    except requests.ConnectTimeout:
        raise ApiFailure("Could not connect to the API in time; the request was not sent.") from None
    except requests.Timeout:
        message = f"The API did not answer within {int(timeout)} s."
        raise ApiFailure(message + (MAYBE_RECORDED if is_post else " It may be waking up.")) from None
    except requests.RequestException as exc:
        message = f"The API could not be reached ({type(exc).__name__})."
        raise ApiFailure(message + (MAYBE_RECORDED if is_post else "")) from None
    if response.status_code not in accept:
        raise _error_from(response, is_post)
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        if response.status_code != 200:
            raise _error_from(response, is_post)
        raise ApiFailure("The API answered with something that is not the expected JSON.")
    return body


# ----------------------------------------------------------------------- reads
def health(base_url: str) -> dict:
    return _request("GET", base_url, "/healthz")


def readiness(base_url: str) -> dict:
    """``/readyz`` answers 503 with the same body shape when something is not ready."""
    body = _request("GET", base_url, "/readyz", timeout=180, accept=(200, 503))
    if "ready" not in body or not isinstance(body.get("components"), dict):
        raise ApiFailure("The API is not ready and did not say why.", 503)
    return body


def metrics(base_url: str) -> dict:
    body = _request("GET", base_url, "/metrics")
    if not isinstance(body.get("runs"), list) or not isinstance(body.get("comparison"), dict):
        raise ApiFailure("The /metrics response does not have the expected shape.")
    return body


# -------------------------------------------------------------------- payloads
def vae_prior_payload(seed: int, batch_size: int) -> dict:
    return {"seed": int(seed), "batch_size": int(batch_size)}


def vae_interpolation_payload(z_start: list, z_end: list, steps: int) -> dict:
    return {"interpolate": {"z_start": list(z_start), "z_end": list(z_end), "steps": int(steps)}}


def ddpm_payload(*, sampler: str, steps: int, eta: float, seed: int, batch_size: int, clip_x0: bool,
                 weights: str, trajectory_frames: Optional[int] = None) -> dict:
    payload = {
        "sampler": sampler, "seed": int(seed), "batch_size": int(batch_size),
        "clip_x0": bool(clip_x0), "weights": weights,
    }
    if sampler == "ddim":  # ancestral DDPM has fixed steps and eta
        payload.update(steps=int(steps), eta=float(eta))
    if trajectory_frames is not None:
        payload["trajectory_frames"] = int(trajectory_frames)
    return payload


def ddpm_problem(payload: dict) -> Optional[str]:
    """Why the server would refuse this request, or None."""
    steps = payload.get("steps", TRAIN_STEPS)
    batch = payload["batch_size"]
    if not 1 <= batch <= MAX_BATCH:
        return f"Batch size must be 1 to {MAX_BATCH}."
    if batch * steps > STEP_BUDGET:
        return (f"batch x steps = {batch * steps} exceeds the limit of {STEP_BUDGET}. "
                f"At {steps} steps the largest batch is {max(STEP_BUDGET // steps, 0)}.")
    if payload["sampler"] == "ddim" and steps == TRAIN_STEPS and payload.get("eta") == 1.0:
        return "1000 steps with eta=1 is exactly DDPM: choose the 'ddpm' sampler."
    if "trajectory_frames" in payload and batch != 1:
        return "The denoising animation needs batch size 1."
    if payload["seed"] + batch - 1 > MAX_SEED:
        return f"seed + batch - 1 must not exceed {MAX_SEED}."
    return None


# -------------------------------------------------------------------- sampling
def decode_png(text: Any) -> bytes:
    """Strictly decode a base64 PNG field; raises ApiFailure otherwise."""
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, TypeError, ValueError):
        raw = b""
    if not raw.startswith(PNG_MAGIC):
        raise ApiFailure("The API returned an image that is not a valid PNG.")
    return raw


def check_samples(body: dict) -> dict:
    """Adds decoded ``png`` bytes to each sample after checking them against ``sha256``."""
    samples = body.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ApiFailure("The API response contains no samples." + MAYBE_RECORDED)
    for sample in samples:
        if not isinstance(sample, dict) or not {"sample_id", "index", "seed", "sha256", "image_png"} <= set(sample):
            raise ApiFailure("A sample in the API response is incomplete." + MAYBE_RECORDED)
        sample["png"] = decode_png(sample["image_png"])
        if hashlib.sha256(sample["png"]).hexdigest() != sample["sha256"]:
            raise ApiFailure(
                f"Sample {sample['sample_id']}: the image does not match its reported SHA-256."
            )
    return body


def sample_vae(base_url: str, payload: dict) -> dict:
    return check_samples(_request("POST", base_url, "/sample_vae", json=payload, timeout=SAMPLE_TIMEOUT))


def sample_ddpm(base_url: str, payload: dict) -> dict:
    return check_samples(_request("POST", base_url, "/sample_ddpm", json=payload, timeout=SAMPLE_TIMEOUT))


def check_trajectory(sample: dict) -> list:
    """The denoising frames of this sample, or ApiFailure saying why none can be shown."""
    frames = sample.get("trajectory")
    if not frames:
        raise ApiFailure(
            "The API returned no denoising frames for this sample (the server may not support them). "
            "No animation is shown."
        )
    bad = ApiFailure("The denoising frames are malformed or do not end at this sample. No animation is shown.")
    if not isinstance(frames, list) or len(frames) < 2 or not all(isinstance(f, dict) for f in frames):
        raise bad
    steps = [f.get("timestep") for f in frames]
    if steps[-1] != "final" or not all(type(t) is int for t in steps[:-1]):
        raise bad
    if any(a <= b for a, b in zip(steps[:-1], steps[1:-1])):
        raise bad
    try:
        for frame in frames:
            decode_png(frame.get("x_t_png"))
            decode_png(frame.get("x0_pred_png"))
    except ApiFailure:
        raise bad from None
    if frames[-1]["x0_pred_png"] != sample.get("image_png"):
        raise bad
    return frames


# -------------------------------------------------------------- reconstruction
def upload_content_type(data: bytes) -> str:
    """From the file's own bytes, not its name."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise ApiFailure(f"The image is {len(data)} bytes; the limit is {MAX_UPLOAD_BYTES} (1 MiB).")
    if data.startswith(PNG_MAGIC):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    raise ApiFailure("Only PNG and JPEG images are accepted.")


def reconstruct(base_url: str, data: bytes, invert: bool) -> dict:
    body = _request(
        "POST", base_url, "/reconstruct_vae", data=data, timeout=SAMPLE_TIMEOUT,
        params={"invert": "true" if invert else "false"},
        headers={"Content-Type": upload_content_type(data)},
    )
    if not {"input_sha256", "recon_mse", "reconstruction_png"} <= set(body):
        raise ApiFailure("The reconstruction response is incomplete.")
    if body["input_sha256"] != hashlib.sha256(data).hexdigest():
        raise ApiFailure("The API reports a different input hash than the file sent; result discarded.")
    body["png"] = decode_png(body["reconstruction_png"])
    return body
