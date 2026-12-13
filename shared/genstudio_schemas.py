"""Request/response models for the GenStudio MNIST endpoints.

Kept apart from ``shared/schemas.py`` (the legacy synthetic-shape contract).
Server-configured limits (batch size, DDPM step budget) are checked in
``api/genstudio.py``; the bounds here are hard ceilings.
"""
from __future__ import annotations

from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

HARD_MAX_BATCH = 256
MAX_SEED = 2**32 - 1
MAX_LATENT_ABS = 100.0

LatentValue = Annotated[float, Field(ge=-MAX_LATENT_ABS, le=MAX_LATENT_ABS, allow_inf_nan=False)]
Latent = Annotated[List[LatentValue], Field(min_length=1, max_length=4096)]
Seed = Annotated[int, Field(ge=0, le=MAX_SEED)]
BatchSize = Annotated[int, Field(ge=1, le=HARD_MAX_BATCH)]


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelt setting must not be ignored


class Interpolation(_Request):
    z_start: Latent
    z_end: Latent
    steps: int = Field(8, ge=2, le=HARD_MAX_BATCH)


class SampleVaeRequest(_Request):
    """Exactly one source of latents: the prior (default), ``latents`` or ``interpolate``."""

    batch_size: Optional[BatchSize] = Field(None, description="Prior samples only; default 1.")
    seed: Optional[Seed] = Field(None, description="Prior samples only; default 0.")
    latents: Optional[List[Latent]] = Field(None, min_length=1, max_length=HARD_MAX_BATCH)
    interpolate: Optional[Interpolation] = None

    @model_validator(mode="after")
    def _one_source(self):
        supplied = [x for x in (self.latents, self.interpolate) if x is not None]
        if len(supplied) > 1:
            raise ValueError("give latents or interpolate, not both")
        if supplied and (self.batch_size is not None or self.seed is not None):
            raise ValueError("batch_size and seed only apply to prior samples")
        if not supplied and (self.seed or 0) + (self.batch_size or 1) - 1 > MAX_SEED:
            raise ValueError(f"seed + batch_size - 1 must not exceed {MAX_SEED}")
        return self


class SampleDdpmRequest(_Request):
    batch_size: BatchSize = 1
    seed: Seed = 0
    sampler: Literal["ddim", "ddpm"] = "ddim"
    steps: Optional[int] = Field(None, ge=1, le=100_000, description="ddim default 50; ddpm uses all T.")
    eta: Optional[float] = Field(None, ge=0, le=1, allow_inf_nan=False, description="ddim default 0; ddpm is 1.")
    clip_x0: bool = True
    weights: Literal["ema", "raw"] = "ema"

    @model_validator(mode="after")
    def _seeds_fit(self):
        if self.seed + self.batch_size - 1 > MAX_SEED:
            raise ValueError(f"seed + batch_size - 1 must not exceed {MAX_SEED}")
        return self


class _Response(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


class AuditedSample(_Response):
    sample_id: str
    index: int
    seed: int = Field(..., description="This image's own seed (0 and unused for a supplied latent).")
    image_png: str = Field(..., description="base64 of the exact PNG bytes that were hashed.")
    sha256: str
    provenance_url: str
    z: Optional[List[float]] = None


class SampleResponse(_Response):
    model_family: Literal["vae", "ddpm"]
    run_id: int
    checkpoint_sha256: str
    key_id: str
    settings: Dict[str, Any] = Field(..., description="Settings shared by every image in this request.")
    samples: List[AuditedSample]


class ReconstructionResponse(_Response):
    run_id: int
    checkpoint_sha256: str
    input_sha256: str = Field(..., description="Hash of the uploaded bytes; the only thing stored.")
    reconstruction_png: str
    reconstruction_sha256: str
    recon_mse: float = Field(..., description="Against the preprocessed 28x28 input. Not stored.")
    output_persisted: Literal[False] = False


class SampleRun(_Response):
    model_family: Optional[str] = None
    training_duration: Optional[float] = None
    fid: Optional[float] = None
    is_score: Optional[float] = None


class SampleManifestInfo(_Response):
    key_id: Optional[str] = None
    signature_alg: Optional[str] = None
    signed_at: Optional[str] = None
    checkpoint_sha256: Optional[str] = None


class SampleSummary(_Response):
    sample_id: str
    run_id: int
    sample_hash: str
    seed: int
    settings: Any
    thumbnail_b64: Optional[str]
    created_at: str
    run: Optional[SampleRun]
    manifest: Optional[SampleManifestInfo]
    provenance_url: str


class SamplePage(_Response):
    items: List[SampleSummary]
    total: int
    limit: int
    offset: int


class PublicKeyResponse(_Response):
    key_id: str
    algorithm: Literal["Ed25519"] = "Ed25519"
    public_key_pem: str
    trust_note: str


class Metric(_Response):
    status: Literal["evaluated", "not evaluated"]
    value: Optional[float] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None


class RunMetrics(_Response):
    run_id: int
    model_family: str
    configured_for_serving: bool
    created_at: str
    training_duration_seconds: Optional[float]
    checkpoint_sha256: Optional[str]
    training_metrics: Optional[Dict[str, Any]] = Field(None, description="As recorded at registration.")
    dataset: Optional[Dict[str, Any]]
    fid: Metric
    inception_score: Metric


class MetricsResponse(_Response):
    runs: List[RunMetrics]


class Readiness(_Response):
    ready: bool
    components: Dict[str, str]
