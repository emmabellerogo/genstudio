"""Authorised, bounded evaluation jobs behind FastAPI.

Off unless ``GENSTUDIO_ENABLE_EVALUATION=true`` AND ``GENSTUDIO_EVAL_TOKEN`` (32+
characters) is set; every call needs ``Authorization: Bearer <token>``. Writing
results to the database also needs ``GENSTUDIO_ENABLE_EVALUATION_PERSIST=true``.

One job at a time, in a thread of THIS process. It holds a generation slot, so
sampling requests get 429 meanwhile. Job state is in memory: a restart or redeploy
loses it (result files already written stay on that machine's disk). Run one
worker. The time limit is checked between batches and bootstrap replicates, so a
job can overrun by one such step.
"""
from __future__ import annotations

import hmac
import logging
import os
import threading
import uuid
from typing import Literal, Optional

from fastapi import APIRouter, Depends, Header
from pydantic import BaseModel, ConfigDict, Field

from api import db, evaluation, model_registry
from api.genstudio import ApiError, compute_slot
from api.model_registry import ModelError

log = logging.getLogger("genstudio")
router = APIRouter(tags=["evaluation"])

MIN_TOKEN_CHARS = 32
DEFAULT_TIMEOUT_SECONDS = 3 * 3600
MAX_JOBS_KEPT = 20

_jobs: dict[str, dict] = {}
_active = threading.Lock()  # held for the life of the one running job


class EvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    families: list[Literal["vae", "ddpm"]] = Field(["vae", "ddpm"], min_length=1, max_length=2)
    n_samples: int = Field(evaluation.CANONICAL_N, ge=20, le=evaluation.TEST_SET_SIZE)
    smoke: bool = False
    bootstrap: int = Field(1000, ge=0, le=5000)
    fid_bootstrap: int = Field(0, ge=0, le=1000)


def _enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true")


def require_operator(authorization: str = Header("", max_length=600)) -> None:
    token = os.environ.get("GENSTUDIO_EVAL_TOKEN", "")
    if not _enabled("GENSTUDIO_ENABLE_EVALUATION") or len(token) < MIN_TOKEN_CHARS:
        raise ApiError(403, "evaluation_disabled", "evaluation is not enabled on this server")
    scheme, _, supplied = authorization.partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(supplied.encode(), token.encode()):
        raise ApiError(401, "unauthorized", "a valid bearer token is required",
                       headers={"WWW-Authenticate": "Bearer"})


def _timeout_seconds() -> int:
    value = os.environ.get("GENSTUDIO_EVAL_TIMEOUT_SECONDS", "").strip()
    return int(value) if value.isdigit() and int(value) > 0 else DEFAULT_TIMEOUT_SECONDS


def _limit(name: str, default: int, *, allow_zero: bool = False) -> int:
    raw = os.environ.get(name, str(default)).strip()
    if not raw.isdigit() or (not allow_zero and int(raw) == 0):
        raise ApiError(503, "evaluation_config_invalid", f"invalid server setting: {name}")
    return int(raw)


def hosted_settings(req: EvaluationRequest) -> evaluation.Settings:
    """Explicit operator limits, checked before acquiring a compute slot.

    Small batches reduce peak activations but do not guarantee a RAM budget;
    even a smoke job still loads the full Inception network.
    """
    caps = (
        (req.n_samples, _limit("GENSTUDIO_EVAL_MAX_SAMPLES", 10000)),
        (req.bootstrap, _limit("GENSTUDIO_EVAL_MAX_IS_BOOTSTRAP", 1000, allow_zero=True)),
        (req.fid_bootstrap, _limit("GENSTUDIO_EVAL_MAX_FID_BOOTSTRAP", 0, allow_zero=True)),
    )
    if any(requested > maximum for requested, maximum in caps):
        raise ApiError(422, "evaluation_resource_limit", "requested samples or bootstrap repetitions exceed server limits")
    try:
        return evaluation.Settings(
            n_samples=req.n_samples, smoke=req.smoke, bootstrap=req.bootstrap, fid_bootstrap=req.fid_bootstrap,
            generation_batch=_limit("GENSTUDIO_EVAL_GENERATION_BATCH", 8),
            feature_batch=_limit("GENSTUDIO_EVAL_FEATURE_BATCH", 1),
            generation_device=os.environ.get("GENSTUDIO_EVAL_DEVICE", "").strip() or "cpu",
            feature_device=os.environ.get("GENSTUDIO_EVAL_DEVICE", "").strip() or "cpu",
        )
    except evaluation.EvaluationError as exc:
        raise ApiError(422, "invalid_evaluation_settings", str(exc)) from None


def _public(job: dict) -> dict:
    return {k: v for k, v in job.items() if k != "records"}


def _run(job: dict, settings: evaluation.Settings, families: list, slot) -> None:
    try:
        check = evaluation.make_check(job["timeout_seconds"])
        models = [model_registry.get_model(f) for f in families]
        records = evaluation.run_evaluation(
            models, settings, check=check, progress=lambda message: job.update(progress=message)
        )
        job["records"] = records
        job["results"] = [
            {k: r[k] for k in ("evaluation_id", "model", "sampler", "canonical", "smoke", "metrics")}
            for r in records
        ]
        job["status"] = "succeeded"
    except evaluation.EvaluationTimeout as exc:
        job.update(status="timed_out", error=str(exc))
    except (evaluation.EvaluationError, ModelError) as exc:
        job.update(status="failed", error=str(exc))
    except Exception as exc:  # the message may hold paths; report the type only
        log.warning("evaluation failed: %s", type(exc).__name__)
        job.update(status="failed", error=f"internal error ({type(exc).__name__})")
    finally:
        slot.__exit__(None, None, None)
        _active.release()


@router.post("/evaluations", status_code=202, dependencies=[Depends(require_operator)])
def start_evaluation(req: EvaluationRequest) -> dict:
    """Start a job; poll ``GET /evaluations/{job_id}``. Nothing is written to the database."""
    families = list(dict.fromkeys(req.families))
    settings = hosted_settings(req)
    if not _active.acquire(blocking=False):
        raise ApiError(409, "evaluation_running", "an evaluation is already running")
    started = False
    slot = compute_slot()
    try:
        slot.__enter__()  # raises 429 if generation is using the CPU
        try:
            job = {
                "job_id": uuid.uuid4().hex, "status": "running", "progress": "starting",
                "timeout_seconds": _timeout_seconds(), "durable": False,
            }
            while len(_jobs) >= MAX_JOBS_KEPT:
                _jobs.pop(next(iter(_jobs)))
            _jobs[job["job_id"]] = job
            accepted = _public(job)
            threading.Thread(target=_run, args=(job, settings, families, slot), daemon=True).start()
            started = True
            return accepted
        finally:
            if not started:
                slot.__exit__(None, None, None)
    finally:
        if not started:
            _active.release()


def _job(job_id: str) -> dict:
    job = _jobs.get(job_id)
    if job is None:
        raise ApiError(404, "job_not_found", "no such job (jobs are lost when the server restarts)")
    return job


@router.get("/evaluations/{job_id}", dependencies=[Depends(require_operator)])
def evaluation_status(job_id: str) -> dict:
    return _public(_job(job_id))


@router.post("/evaluations/{job_id}/persist", dependencies=[Depends(require_operator)])
def persist_job(job_id: str) -> dict:
    """Explicitly store a finished job's results. Safe to repeat."""
    if not _enabled("GENSTUDIO_ENABLE_EVALUATION_PERSIST"):
        raise ApiError(403, "persistence_disabled", "storing evaluation results is not enabled on this server")
    job = _job(job_id)
    if job["status"] != "succeeded":
        raise ApiError(409, "evaluation_not_finished", "only a succeeded job can be stored")
    persisted = []
    for record in job["records"]:
        try:
            persisted.append(evaluation.persist_record(record, db))
        except evaluation.EvaluationError as exc:
            raise ApiError(422, "not_persistable", str(exc), persisted=persisted) from None
        except Exception as exc:
            log.warning("storing an evaluation failed: %s (code=%s)", type(exc).__name__, getattr(exc, "code", None))
            raise ApiError(503, "database_unavailable", "the database is unavailable; safe to retry",
                           persisted=persisted) from None
    return {"persisted": persisted}
