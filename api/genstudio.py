"""GenStudio endpoints: audited MNIST sampling, reconstruction and audit reads.

Order of work for a sampling request: load the signer and the verified model,
generate every image, sign every record, then log them one transaction at a time.
The batch is NOT atomic: if logging fails part way, the earlier samples stay
committed, the error lists their ids, and no images are returned.

Handlers that compute are plain ``def`` (FastAPI runs them in a worker thread), and
a process-wide slot bounds how many compute at once. Everything here is read-only
over HTTP apart from audit rows; no endpoint trains or registers a model.
"""
from __future__ import annotations

import base64
import logging
import math
import os
import threading
from contextlib import contextmanager
from typing import Optional
from uuid import UUID

import httpx
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi import APIRouter, FastAPI, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from postgrest.exceptions import APIError

from api import db, model_registry
from api.model_registry import ModelError
from api.provenance import ProvenanceError, ddpm_settings, sha256_hex, vae_settings
from api.sample_log import (
    MissingManifestError,
    SampleConflictError,
    SampleLogError,
    get_sample_audit,
    log_sample,
    prepare_sample,
)
from api.signing_keys import load_signer
from api.thumbnails import ThumbnailError, check_thumbnail_b64
from shared.genstudio_schemas import (
    MetricsResponse,
    PublicKeyResponse,
    Readiness,
    ReconstructionResponse,
    SampleDdpmRequest,
    SamplePage,
    SampleResponse,
    SampleVaeRequest,
)

log = logging.getLogger("genstudio")
router = APIRouter()

SANITIZED_VALIDATION_PATHS = {"/sample_vae", "/sample_ddpm", "/reconstruct_vae", "/samples"}
DEFAULT_DDIM_STEPS = 50


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: Optional[dict] = None, **extra):
        super().__init__(message)
        self.status, self.headers = status, headers
        self.detail = {"code": code, "message": message, **extra}


def _setting(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value.isdigit() and int(value) > 0 else default


def max_batch() -> int:
    return _setting("GENSTUDIO_MAX_BATCH", 64)


def max_ddpm_steps() -> int:
    """Budget for batch_size x steps in one request (10-25 s measured on an M-series laptop)."""
    return _setting("GENSTUDIO_MAX_DDPM_STEPS", 4000)


_slots: Optional[threading.BoundedSemaphore] = None
_slots_lock = threading.Lock()


@contextmanager
def compute_slot():
    """Refuse (429) rather than queue when the CPU is already busy."""
    global _slots
    with _slots_lock:
        if _slots is None:
            _slots = threading.BoundedSemaphore(_setting("GENSTUDIO_MAX_CONCURRENT", 1))
        slots = _slots
    if not slots.acquire(blocking=False):
        raise ApiError(429, "busy", "another generation is running; retry shortly", headers={"Retry-After": "5"})
    try:
        yield
    finally:
        slots.release()


def _signer():
    try:
        return load_signer()
    except Exception as exc:  # the message could describe the key setup; log the type only
        log.warning("signing unavailable: %s", type(exc).__name__)
        raise ApiError(503, "signing_unavailable", "provenance signing is not available") from None


def _database(call, *args):
    try:
        return call(*args)
    except Exception as exc:
        log.warning("database call failed: %s (code=%s)", type(exc).__name__, getattr(exc, "code", None))
        raise ApiError(503, "database_unavailable", "the database is unavailable") from None


# --------------------------------------------------------------------- sampling
def _log_batch(records: list) -> None:
    committed: list[str] = []
    for index, record in enumerate(records):
        try:
            try:
                log_sample(record)
            except SampleConflictError:
                raise
            except SampleLogError:
                log_sample(record)  # one retry: safe for the same record, covers a lost reply
        except Exception as exc:
            log.warning("audit logging failed at index %d: %s", index, type(exc).__name__)
            raise ApiError(
                503,
                "audit_logging_failed",
                "audit logging failed, so no images are returned. The batch is not atomic: the ids in "
                "committed_sample_ids are stored and stay stored; unconfirmed_sample_id may or may not "
                "have been stored; later images were not attempted. A retry creates new sample ids.",
                committed_sample_ids=committed,
                failed_index=index,
                unconfirmed_sample_id=record.sample_id,
            ) from None
        committed.append(record.sample_id)


def _audited(model, signer, images: list, shared_settings: dict) -> dict:
    """``images``: ``(png, seed, generation_settings, z_or_None)`` in request order."""
    try:
        records = [
            prepare_sample(
                png_bytes=png,
                run_id=model.run_id,
                checkpoint_sha256=model.checkpoint_sha256,
                seed=seed,
                generation=generation,
                signer=signer,
            )
            for png, seed, generation, _ in images
        ]
    except (ProvenanceError, ThumbnailError) as exc:
        log.warning("signing a sample failed: %s", type(exc).__name__)
        raise ApiError(500, "signing_failed", "the sample could not be signed; nothing was stored") from None
    _log_batch(records)
    return {
        "model_family": model.family,
        "run_id": model.run_id,
        "checkpoint_sha256": model.checkpoint_sha256,
        "key_id": signer.key_id,
        "settings": shared_settings,
        "samples": [
            {
                "sample_id": record.sample_id,
                "index": index,
                "seed": seed,
                "image_png": base64.b64encode(png).decode("ascii"),
                "sha256": record.sample_hash,
                "provenance_url": f"/provenance/{record.sample_id}",
                "z": z,
            }
            for index, (record, (png, seed, _, z)) in enumerate(zip(records, images))
        ],
    }


def _check_batch(n: int) -> None:
    if n > max_batch():
        raise ApiError(422, "batch_too_large", f"at most {max_batch()} images per request")


@router.post("/sample_vae", response_model=SampleResponse, tags=["sampling"])
def sample_vae(req: SampleVaeRequest) -> dict:
    """Decode prior samples, supplied latents or a straight line between two latents."""
    if req.interpolate is not None:
        n = req.interpolate.steps
    else:
        n = len(req.latents) if req.latents is not None else (req.batch_size or 1)
    _check_batch(n)
    with compute_slot():
        signer = _signer()
        model = model_registry.get_model("vae")
        net = model.nets
        import torch

        from api import sampling

        latents = req.latents
        if req.interpolate is not None:
            a, b = req.interpolate.z_start, req.interpolate.z_end
            if len(a) != net.latent_dim or len(b) != net.latent_dim:
                raise ApiError(422, "wrong_latent_dim", f"latents must have {net.latent_dim} values")
            latents = [
                [(1 - i / (n - 1)) * x + (i / (n - 1)) * y for x, y in zip(a, b)] for i in range(n)
            ]
        if latents is not None and any(len(z) != net.latent_dim for z in latents):
            raise ApiError(422, "wrong_latent_dim", f"latents must have {net.latent_dim} values")

        base_seed = 0 if latents is not None else (req.seed or 0)
        images = []
        for i in range(n):
            if latents is None:
                seed = base_seed + i
                z = sampling.vae_prior_latent(net, seed)
                recorded = None
            else:
                # float32 is what the decoder sees, so that is what gets signed and returned
                seed, z = 0, torch.tensor(latents[i], dtype=torch.float32).tolist()
                recorded = z
            settings = vae_settings(latent_dim=net.latent_dim, torch_version=torch.__version__, z=recorded)
            images.append((sampling.vae_decode_png(net, z), seed, settings, z))
        shared = {
            "latent_source": "prior" if latents is None else "supplied",
            "latent_dim": net.latent_dim,
            "seed_rule": "image i uses seed + i" if latents is None else "no seed: latents supplied",
        }
        return _audited(model, signer, images, shared)


@router.post("/sample_ddpm", response_model=SampleResponse, tags=["sampling"])
def sample_ddpm(req: SampleDdpmRequest) -> dict:
    """Seeded DDPM ancestral or DDIM sampling (EMA weights unless ``weights="raw"``)."""
    _check_batch(req.batch_size)
    with compute_slot():
        signer = _signer()
        model = model_registry.get_model("ddpm")
        total = model.config.timesteps
        if req.sampler == "ddpm":
            if req.steps not in (None, total) or req.eta not in (None, 1.0):
                raise ApiError(
                    422, "invalid_sampler_settings",
                    f"sampler 'ddpm' is ancestral: all {total} steps with eta=1; use 'ddim' to change them",
                )
            steps, eta = total, 1.0
        else:
            steps = req.steps if req.steps is not None else min(DEFAULT_DDIM_STEPS, total)
            eta = 0.0 if req.eta is None else req.eta
            if steps > total:
                raise ApiError(422, "invalid_sampler_settings", f"steps must be at most {total}")
            if steps == total and eta == 1.0:
                raise ApiError(422, "invalid_sampler_settings", "that is exactly DDPM: use sampler 'ddpm'")
        if steps * req.batch_size > max_ddpm_steps():
            raise ApiError(
                422, "step_budget_exceeded",
                f"batch_size x steps must be at most {max_ddpm_steps()}; lower either one",
            )

        import torch

        from api import sampling

        images, trajectory = [], []
        for i in range(req.batch_size):
            seed = req.seed + i
            png, metadata = sampling.ddpm_png(
                model.nets[req.weights], model.schedule,
                seed=seed, steps=steps, eta=eta, clip_x0=req.clip_x0,
                trajectory=trajectory, frames=req.trajectory_frames or 0,
            )
            settings = ddpm_settings(metadata, weights=req.weights, torch_version=torch.__version__)
            images.append((png, seed, settings, None))
        shared = {
            "sampler": images[0][2]["sampler"],
            "steps": steps,
            "eta": eta,
            "clip_x0": req.clip_x0,
            "weights": req.weights,
            "seed_rule": "image i uses seed + i",
        }
        response = _audited(model, signer, images, shared)
        if req.trajectory_frames:  # batch_size is 1; frames are returned, never signed or stored
            encode = lambda png: base64.b64encode(png).decode("ascii")
            response["samples"][0]["trajectory"] = [
                {"timestep": t, "x_t_png": encode(x_t), "x0_pred_png": encode(x0)} for t, x_t, x0 in trajectory
            ]
        return response


# --------------------------------------------------------------- reconstruction
async def _read_body(request: Request, limit: int) -> bytes:
    """Read the raw body into memory only, stopping as soon as it exceeds ``limit``."""
    too_large = ApiError(413, "upload_too_large", f"the image must be at most {limit} bytes")
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        raise too_large
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > limit:
            raise too_large
    return bytes(body)


def _reconstruct(data: bytes, invert: bool) -> dict:
    from api import sampling

    with compute_slot():
        try:
            x = sampling.preprocess_upload(data, invert)
        except sampling.UploadError as exc:
            raise ApiError(422, "invalid_image", str(exc)) from None
        model = model_registry.get_model("vae")
        png, mse = sampling.vae_reconstruction(model.nets, x)
        input_sha256 = sha256_hex(data)
        _database(db.insert_reconstruction_input, input_sha256)  # no hash stored, no result
        return {
            "run_id": model.run_id,
            "checkpoint_sha256": model.checkpoint_sha256,
            "input_sha256": input_sha256,
            "reconstruction_png": base64.b64encode(png).decode("ascii"),
            "reconstruction_sha256": sha256_hex(png),
            "recon_mse": mse,
        }


@router.post(
    "/reconstruct_vae",
    response_model=ReconstructionResponse,
    tags=["sampling"],
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                media: {"schema": {"type": "string", "format": "binary"}}
                for media in ("image/png", "image/jpeg")
            },
        }
    },
)
async def reconstruct_vae(request: Request, invert: bool = False) -> dict:
    """Posterior-mean reconstruction of an uploaded PNG/JPEG sent as the raw body.

    Expects a light digit on a dark background (``invert=true`` for the reverse).
    Only the upload's SHA-256 is stored. The reconstruction is returned but not
    stored, thumbnailed, signed or listed, because it is derived from the upload.
    """
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type not in ("image/png", "image/jpeg"):
        raise ApiError(415, "unsupported_media_type", "send the image bytes as image/png or image/jpeg")
    from api import sampling

    data = await _read_body(request, sampling.MAX_UPLOAD_BYTES)
    return await run_in_threadpool(_reconstruct, data, invert)


# ------------------------------------------------------------------------ reads
def _one(value):
    """PostgREST returns an embedded one-to-one row as an object or a 1-item list."""
    if isinstance(value, list):
        return value[0] if value else None
    return value


def _summary(row: dict) -> dict:
    try:
        check_thumbnail_b64(row["thumbnail_b64"])
        thumbnail = row["thumbnail_b64"]
    except ThumbnailError:
        thumbnail = None
    run, stored = _one(row.get("runs")), _one(row.get("provenance_manifests"))
    manifest = None
    if stored:
        envelope = stored.get("signed_manifest_json") or {}
        payload = envelope.get("payload") or {}
        manifest = {
            "key_id": envelope.get("key_id"),
            "signature_alg": stored.get("signature_alg"),
            "signed_at": stored.get("signed_at"),
            "checkpoint_sha256": (payload.get("model") or {}).get("checkpoint_sha256"),
        }
    return {
        "sample_id": row["id"],
        "run_id": row["run_id"],
        "sample_hash": row["sample_hash"],
        "seed": row["generation_seed"],
        "settings": row["denoising_steps_or_latent_summary"],
        "thumbnail_b64": thumbnail,
        "created_at": row["created_at"],
        "run": run,
        "manifest": manifest,
        "provenance_url": f"/provenance/{row['id']}",
    }


@router.get("/samples", response_model=SamplePage, tags=["audit"])
def list_samples(
    limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0, le=1_000_000)
) -> dict:
    """Newest first. Rows are NOT signature-verified here; fetch the envelope to check one."""
    rows, total = _database(db.list_samples, limit, offset)
    return {"items": [_summary(r) for r in rows], "total": total, "limit": limit, "offset": offset}


@router.get("/provenance/{sample_id}", tags=["audit"])
def provenance(sample_id: UUID) -> dict:
    """The stored signed envelope. The caller verifies it with a key it already trusts."""
    try:
        audit = get_sample_audit(str(sample_id))
    except MissingManifestError:
        raise ApiError(500, "audit_integrity_error", "this sample has no manifest") from None
    except SampleLogError as exc:
        log.warning("provenance lookup failed: %s", type(exc).__name__)
        raise ApiError(503, "database_unavailable", "the database is unavailable") from None
    if audit is None:
        raise ApiError(404, "sample_not_found", "no sample has that id")
    return audit["manifest"]["signed_manifest_json"]


@router.get("/public-key", response_model=PublicKeyResponse, tags=["audit"])
def public_key() -> dict:
    """The key this server signs with now. Discovering it is not the same as trusting it."""
    signer = _signer()
    pem = signer.public_key.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
    return {
        "key_id": signer.key_id,
        "public_key_pem": pem.decode("ascii"),
        "trust_note": (
            "This is what the server claims its key is. A forged or compromised server can publish its "
            "own key, so compare key_id with a copy obtained independently (e.g. the project documentation) "
            "before trusting signatures. Only the current key is listed, not rotated-out ones."
        ),
    }


DATASET_CARD = {
    "name": "MNIST",
    "content": "70,000 grayscale 28x28 images of handwritten digits 0-9, distributed via torchvision",
    "license_note": "commonly distributed as CC BY-SA 3.0; confirm with the source before redistribution",
    "splits": "55,000 train and 5,000 validation (seed 42) from the official 60,000; 10,000 official test",
    "evaluation_reference": "official test images only; never used for training or checkpoint selection",
    "limits": "centred, size-normalised digits; not representative of general handwriting or natural images",
}
METRIC_LIMITATIONS = [
    "FID and IS use an ImageNet-trained InceptionV3; MNIST digits are far outside that domain.",
    "IS is not digit-class accuracy and says nothing about matching the MNIST distribution.",
    "Both metrics depend on the sample count (finite-sample bias); compare only equal conditions.",
    "A bootstrap interval reflects resampling variability only, not bias, retraining or domain mismatch.",
]


def _metric(value, low, high, stored: Optional[dict] = None) -> dict:
    if value is None:
        return {"status": "not evaluated"}
    out = {"status": "evaluated", "value": value, "ci_low": low, "ci_high": high}
    if stored:
        interval = stored.get("interval") or {}
        out["split_std"] = stored.get("split_std")
        out["ci_method"] = interval.get("method") if interval.get("available") else None
        out["ci_unavailable_reason"] = None if interval.get("available") else interval.get("reason")
    return out


def _evaluation_summary(row: dict) -> dict:
    record = row["record"]
    protocol, metrics = record["protocol"], record["metrics"]
    return {
        "evaluation_id": row["id"],
        "recorded_at": row["recorded_at"],
        "canonical": row["canonical"],
        "fid": metrics["fid"]["value"],
        "inception_score": metrics["inception_score"]["value"],
        "sampler": record["sampler"],
        "n_generated": protocol["generation"]["n"],
        "n_reference": protocol["reference"]["n"],
        "protocol_id": record["protocol_id"],
        "comparison_key": record["comparison_key"],
        "protocol": protocol,
        "environment": record["environment"],
        "reference_inception_score": metrics.get("reference_inception_score"),
        "timing": record.get("timing"),
    }


def _history(run_ids: list) -> Optional[dict]:
    """``{run_id: rows}``, or None if unreadable (e.g. migration 006 not applied)."""
    if not run_ids:
        return {}
    try:
        history: dict = {}
        for row in db.run_evaluations(run_ids):
            history.setdefault(row["run_id"], []).append(row)
        return history
    except Exception as exc:
        log.warning("evaluation history unavailable: %s (code=%s)", type(exc).__name__, getattr(exc, "code", None))
        return None


def _comparison(runs: list) -> dict:
    """Only the two SERVED runs, and only when measured under identical conditions."""
    served = {r["model_family"]: r for r in runs if r["configured_for_serving"]}
    if set(served) != {"vae", "ddpm"}:
        return {"comparable": False, "reason": "a served run is missing for one model family"}
    pair = [served["vae"], served["ddpm"]]
    if any(r["evaluation"] is None for r in pair):
        return {"comparable": False, "reason": "both served runs need a stored canonical evaluation"}
    if pair[0]["evaluation"]["comparison_key"] != pair[1]["evaluation"]["comparison_key"]:
        return {"comparable": False, "reason": "the evaluations used different conditions"}
    return {
        "comparable": True,
        "reason": "same reference images, sample count, preprocessing, extractor, versions and feature device",
        "run_ids": [r["run_id"] for r in pair],
    }


def _same_stored_metric(left, right) -> bool:
    """Allow only JSON serialization rounding between float columns and JSONB.

    PostgREST may emit fewer significant digits for double precision columns
    than for the same value in a JSONB record. This is not a metric tolerance
    for comparing different evaluations: materially different values still fail.
    """
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in (left, right)):
        return False
    return math.isfinite(left) and math.isfinite(right) and math.isclose(
        left, right, rel_tol=1e-14, abs_tol=1e-14
    )


@router.get("/metrics", response_model=MetricsResponse, tags=["audit"])
def metrics() -> dict:
    """Stored values for registered MNIST runs. Nothing is computed or filled in here."""
    rows = _database(db.model_runs)
    history = _history([r["id"] for r in rows])
    out = []
    for row in rows:
        hyper = row.get("hyperparameters") or {}
        stored = []
        for item in (history or {}).get(row["id"], []):
            try:
                stored.append((item["record"]["metrics"], _evaluation_summary(item)))
            except (KeyError, TypeError):
                log.warning("skipping a malformed evaluation row for run %s", row["id"])
        # The protocol is attached only if it really produced the numbers on the run row.
        source_metrics, source = next(
            (
                (m, s) for m, s in stored
                if s["canonical"]
                and _same_stored_metric(s["fid"], row.get("fid"))
                and _same_stored_metric(s["inception_score"], row.get("is_score"))
            ),
            ({}, None),
        )
        out.append(
            {
                "run_id": row["id"],
                "model_family": row["model_family"],
                "configured_for_serving": model_registry.configured_run_id(row["model_family"]) == row["id"],
                "created_at": row["created_at"],
                "training_duration_seconds": row.get("training_duration"),
                "checkpoint_sha256": hyper.get("checkpoint_sha256"),
                "training_metrics": hyper.get("training_metrics"),
                "dataset": (
                    {"name": hyper["dataset"], **(hyper.get("dataset_details") or {})}
                    if hyper.get("dataset")
                    else None
                ),
                "fid": _metric(
                    row.get("fid"), row.get("fid_ci_low"), row.get("fid_ci_high"), source_metrics.get("fid")
                ),
                "inception_score": _metric(
                    row.get("is_score"), row.get("is_ci_low"), row.get("is_ci_high"),
                    source_metrics.get("inception_score"),
                ),
                "evaluation": source,
                "evaluation_history": [s for _, s in stored],
            }
        )
    return {
        "runs": out,
        "history_available": history is not None,
        "comparison": _comparison(out),
        "dataset_card": DATASET_CARD,
        "limitations": METRIC_LIMITATIONS,
    }


@router.get("/readyz", response_model=Readiness, tags=["ops"])
def readyz(response: Response) -> dict:
    """Readiness: database, signing key and both models (loaded and cached here).

    ``/healthz`` stays the liveness check and never loads a model.
    """
    components = {"database": "ok" if db.genstudio_tables_readable() else "database_unavailable"}
    try:
        load_signer()
        components["signing"] = "ok"
    except Exception:
        components["signing"] = "signing_unavailable"
    for family in model_registry.FAMILIES:
        try:
            model_registry.get_model(family)
            components[family] = "ok"
        except ModelError as exc:
            components[family] = exc.code
    ready = all(v == "ok" for v in components.values())
    if not ready:
        response.status_code = 503
    return {"ready": ready, "components": components}


# ----------------------------------------------------------------------- wiring
async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse({"detail": exc.detail}, status_code=exc.status, headers=exc.headers)


async def _model_error(_: Request, exc: ModelError) -> JSONResponse:
    return JSONResponse({"detail": {"code": exc.code, "message": exc.message}}, status_code=503)


async def _database_error(_: Request, exc: Exception) -> JSONResponse:
    """For routes that do not catch database errors themselves (the template's)."""
    log.warning("database call failed: %s (code=%s)", type(exc).__name__, getattr(exc, "code", None))
    detail = {"code": "database_unavailable", "message": "the database is unavailable"}
    return JSONResponse({"detail": detail}, status_code=503)


async def _validation_error(request: Request, exc: RequestValidationError):
    """GenStudio paths do not echo the input back (it may be large, or NaN, which
    cannot be serialised). Other routes keep FastAPI's default response."""
    if request.url.path not in SANITIZED_VALIDATION_PATHS:
        return await request_validation_exception_handler(request, exc)
    errors = [
        {"type": e["type"], "loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()[:10]
    ]
    return JSONResponse({"detail": errors}, status_code=422)


def install(app: FastAPI) -> None:
    app.include_router(router)
    app.add_exception_handler(ApiError, _api_error)
    app.add_exception_handler(ModelError, _model_error)
    app.add_exception_handler(httpx.HTTPError, _database_error)
    app.add_exception_handler(APIError, _database_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
