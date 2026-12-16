"""Evaluation, timing, persistence and API checks. Offline: no Inception weights,
no torch-fidelity downloads, no database (a fake feature extractor and client)."""
from __future__ import annotations

import copy
import json
import threading
import time
import weakref

import numpy as np
import pytest
import torch

from api import evaluation, model_registry
from api.benchmark import summarize, time_trials
from api.evaluation import EvaluationError, EvaluationTimeout, Settings
from api.mnist_ddpm import DiffusionSchedule, sample_images
from api.sampling import ddpm_png, png_bytes, vae_decode_png, vae_prior_latent
from tests.test_genstudio_api import env  # noqa: F401  (fixture: tiny models, fake database)

TOKEN = "t" * 40


class FakeExtractor:
    """Deterministic small features in place of InceptionV3."""

    def __init__(self):
        self.seen = []

    def __call__(self, batch):
        assert batch.dtype == torch.uint8 and batch.shape[1:] == (3, 28, 28)
        self.seen.append(len(batch))
        flat = batch.float().flatten(1) / 255
        return flat[:, 300:308], flat[:, 400:410] * 5


class FakeTestSet:
    def __getitem__(self, i):
        return torch.rand(1, 28, 28, generator=torch.Generator().manual_seed(i)), 0

    def __len__(self):
        return 10_000


@pytest.fixture
def models(env):  # noqa: F811
    return [model_registry.get_model(f) for f in ("vae", "ddpm")]


def small(**changes):
    values = dict(n_samples=24, ddim_steps=4, generation_batch=10, feature_batch=7,
                  isc_splits=2, bootstrap=5)
    return Settings(**{**values, **changes})


def run(models, tmp_path, settings=None, **kwargs):
    return evaluation.run_evaluation(
        models, settings or small(), extractor=FakeExtractor(), test_dataset=FakeTestSet(),
        out_dir=tmp_path / "eval", **kwargs,
    )


# ------------------------------------------------------- preprocessing, selection
def test_preprocessing_quantises_once_and_repeats_gray():
    x = torch.tensor([0.0, 0.5, 1.0]).repeat(262)[:784].view(1, 1, 28, 28)
    out = evaluation.to_uint8_rgb(x)
    assert out.dtype == torch.uint8 and out.shape == (1, 3, 28, 28)  # no resize, no normalisation
    assert torch.equal(out[0, 0], out[0, 1]) and torch.equal(out[0, 1], out[0, 2])
    assert out[0, 0, 0, :3].tolist() == [0, 128, 255]
    for bad in (x * 2, x - 1, torch.full_like(x, float("nan")), x.repeat(1, 3, 1, 1), x.to(torch.uint8)):
        with pytest.raises(EvaluationError):
            evaluation.to_uint8_rgb(bad)


def test_reference_selection_is_fixed():
    a = evaluation.select_reference_indices(50)
    assert a == evaluation.select_reference_indices(50) == sorted(set(a)) and len(a) == 50
    assert set(a) <= set(evaluation.select_reference_indices(60))  # nested
    assert evaluation.select_reference_indices(50, seed=1) != a
    assert evaluation.select_reference_indices(10_000) == list(range(10_000))
    assert evaluation.indices_sha256([1, 23]) != evaluation.indices_sha256([12, 3])
    with pytest.raises(EvaluationError):
        evaluation.select_reference_indices(10_001)


@pytest.mark.parametrize("batch", [3, 24])
def test_batched_generation_matches_the_api_per_image_path(models, batch):
    vae, ddpm = models
    settings = small(generation_batch=batch, base_seed=11)
    for model in models:
        images = evaluation.generate_images(model, settings, lambda: None)
        assert images.shape == (24, 1, 28, 28)
        for i in (0, 23):
            if model is vae:
                served = vae_decode_png(vae.nets, vae_prior_latent(vae.nets, 11 + i))
            else:
                served = ddpm_png(ddpm.nets["ema"], ddpm.schedule, seed=11 + i, steps=4, eta=0.0,
                                  clip_x0=True)[0]
            expected = evaluation.to_uint8_rgb(images[i : i + 1])[0, 0]
            actual = torch.frombuffer(bytearray(_pixels(served)), dtype=torch.uint8).view(28, 28)
            assert (expected.int() - actual.int()).abs().max() <= 1  # float32 batch rounding


def _pixels(png):
    import io

    from PIL import Image

    return Image.open(io.BytesIO(png)).tobytes()


def test_supplied_noise_needs_a_deterministic_sampler(models):
    ddpm = models[1]
    with pytest.raises(ValueError):
        sample_images(ddpm.nets["ema"], DiffusionSchedule(ddpm.config), 1, steps=4, eta=1.0,
                      x_T=torch.zeros(1, 1, 28, 28))


# ------------------------------------------------------- metrics and intervals
def test_metrics_and_intervals_on_small_features():
    g = torch.Generator().manual_seed(0)
    a, b = torch.rand(200, 6, generator=g), torch.rand(200, 6, generator=g) + 0.5
    logits = torch.randn(200, 10, generator=g)
    assert evaluation.compute_fid(a, a) == pytest.approx(0, abs=1e-4)
    assert evaluation.compute_fid(a, b) > 1
    assert evaluation.symmetric_fid(a, b) == pytest.approx(evaluation.compute_fid(a, b), rel=1e-4)
    constant = a.clone()
    constant[:, 0] = 1  # singular covariance takes the eigendecomposition path
    assert evaluation.symmetric_fid(constant, b) == pytest.approx(evaluation.compute_fid(constant, b), rel=1e-4)
    point, split_std = evaluation.compute_isc(logits, splits=4)
    assert point >= 1 and split_std >= 0
    interval = evaluation.bootstrap_isc(logits, point, 20, 4, lambda: None)
    assert interval == evaluation.bootstrap_isc(logits, point, 20, 4, lambda: None)  # seeded
    assert interval["low"] <= point <= interval["high"] and interval["replicates"] == 20


def test_fid_interval_is_marked_unavailable_rather_than_substituted(monkeypatch):
    a, b = torch.rand(30, 4), torch.rand(30, 4)
    out = evaluation.bootstrap_fid(a, b, 0.1, 10, lambda: None)
    assert out["available"] is False and "rank-deficient" in out["reason"] and "low" not in out
    monkeypatch.setattr(evaluation, "FID_DIM", 4)
    point = evaluation.compute_fid(a, b)
    assert "not requested" in evaluation.bootstrap_fid(a, b, point, 0, lambda: None)["reason"]
    assert evaluation.bootstrap_fid(a, b, point, 10, lambda: None)["available"]
    assert not evaluation.bootstrap_fid(a, b, point + 5, 10, lambda: None)["available"]  # formula check


# ------------------------------------------------------------ records, failures
def test_run_writes_reproducible_records_with_one_shared_reference(models, tmp_path):
    first, second = run(models, tmp_path), run(models, tmp_path)
    vae, ddpm = first
    for x, y in zip(first, second):
        assert x["metrics"] == y["metrics"] and x["generated_pixels_sha256"] == y["generated_pixels_sha256"]
        assert x["protocol_id"] == y["protocol_id"] and x["evaluation_id"] != y["evaluation_id"]
    assert vae["comparison_key"] == ddpm["comparison_key"] and vae["protocol_id"] != ddpm["protocol_id"]
    assert vae["protocol"]["reference"] == ddpm["protocol"]["reference"]
    assert vae["model"]["checkpoint_sha256"] == models[0].checkpoint_sha256
    assert ddpm["sampler"]["label"].startswith("DDPM-trained, DDIM sampling (4 steps, eta=0)")
    assert not vae["canonical"] and not ddpm["canonical"]
    for key in ("torch", "torch-fidelity", "numpy"):
        assert vae["environment"]["versions"][key]
    folders = sorted((tmp_path / "eval").iterdir())
    assert len(folders) == 2
    names = {p.name for p in folders[0].iterdir()}
    assert {"reference_indices.json", "result_vae.json", "result_ddpm.json", "features_vae.npz"} <= names
    saved = json.loads((folders[0] / "result_vae.json").read_text())
    assert str(tmp_path) not in json.dumps(saved)  # no local paths


def test_limits_and_time_budget(models, tmp_path):
    for bad in ({"n_samples": 3}, {"n_samples": 10_001}, {"n_samples": 600, "smoke": True},
                {"bootstrap": 1}, {"generation_batch": 0}, {"feature_device": "tpu"}):
        with pytest.raises(EvaluationError):
            small(**bad)
    ticks = iter([0, 1, 100])
    check = evaluation.make_check(10, clock=lambda: next(ticks))
    check()
    with pytest.raises(EvaluationTimeout):
        check()

    def expired():
        raise EvaluationTimeout("out of time")

    with pytest.raises(EvaluationTimeout):
        run(models, tmp_path, check=expired)


def test_weights_must_exist_and_match_the_pinned_hash(tmp_path):
    with pytest.raises(EvaluationError, match="missing"):
        evaluation.verify_weights(tmp_path / "absent.pth")
    (tmp_path / "wrong.pth").write_bytes(b"not the weights")
    with pytest.raises(EvaluationError, match="SHA-256"):
        evaluation.verify_weights(tmp_path / "wrong.pth")


# ------------------------------------------------------------- memory footprint
def test_self_loaded_extractor_is_loaded_late_and_released_before_metrics(models, tmp_path, monkeypatch):
    events, refs, held_during_metrics = [], [], []

    class TrackedExtractor(FakeExtractor):
        def __init__(self):
            super().__init__()
            self.cycle = self  # reference counting alone cannot free it: needs gc.collect

        def __call__(self, batch):
            events.append("extract")
            return super().__call__(batch)

    def load(device, path=None):
        events.append("load")
        extractor = TrackedExtractor()
        refs.append(weakref.ref(extractor))  # weak only: the test must not keep it alive
        return extractor

    def spy(name, event):
        real = getattr(evaluation, name)

        def wrapper(*args, **kwargs):
            if event == "metric":
                held_during_metrics.append(any(ref() is not None for ref in refs))
            events.append(event)
            return real(*args, **kwargs)

        monkeypatch.setattr(evaluation, name, wrapper)

    monkeypatch.setattr(evaluation, "load_extractor", load)
    monkeypatch.setattr(evaluation, "load_test_dataset", FakeTestSet)
    spy("generate_batch", "generate")
    spy("compute_fid", "metric")
    spy("compute_isc", "metric")

    evaluation.run_evaluation(models, small(), out_dir=tmp_path / "eval")

    assert events.count("load") == 1
    loaded, first_metric = events.index("load"), events.index("metric")
    # 24 samples in batches of 10, for both models, all before InceptionV3 exists
    assert events[:loaded] == ["generate"] * 6
    assert "generate" not in events[loaded:]
    # reference + two generated sets in batches of 7, all before any metric
    assert events[loaded + 1 : first_metric] == ["extract"] * 12
    assert "extract" not in events[first_metric:]
    assert held_during_metrics and not any(held_during_metrics)


def test_self_loaded_and_injected_extractors_give_identical_results(models, tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("a supplied extractor must be used")

    monkeypatch.setattr(evaluation, "load_extractor", unexpected)
    injected = run(models, tmp_path / "injected")
    monkeypatch.setattr(evaluation, "load_extractor", lambda device, path=None: FakeExtractor())
    loaded = evaluation.run_evaluation(
        models, small(), test_dataset=FakeTestSet(), out_dir=tmp_path / "loaded" / "eval"
    )

    def stable(record):
        return {k: v for k, v in record.items() if k not in ("evaluation_id", "created_at", "seconds")}

    assert [stable(r) for r in loaded] == [stable(r) for r in injected]
    for family in ("vae", "ddpm"):
        a, b = (
            next((tmp_path / name / "eval").glob(f"*/features_{family}.npz")) for name in ("injected", "loaded")
        )
        with np.load(a) as left, np.load(b) as right:
            assert sorted(left.files) == sorted(right.files)
            for key in left.files:
                assert np.array_equal(left[key], right[key]), (family, key)


@pytest.mark.parametrize("cached", [True, False])
def test_evaluation_constructs_only_the_test_split(monkeypatch, cached):
    from api import mnist_data

    built, dataset = [], object()

    def fake_mnist(root, train, download, transform=None):
        built.append((train, download))
        if not cached:
            raise RuntimeError("Dataset not found")
        return dataset

    monkeypatch.setattr(mnist_data.datasets, "MNIST", fake_mnist)
    if cached:
        assert evaluation.load_test_dataset() is dataset
    else:
        with pytest.raises(EvaluationError, match="not cached"):
            evaluation.load_test_dataset()
    assert built == [(False, False)]


# -------------------------------------------------------------------- timing
def test_timing_excludes_warmup_and_reports_variation():
    now, calls = [0.0], []
    durations = iter([9.0, 1.0, 2.0, 3.0])

    def work():
        calls.append(1)
        now[0] += next(durations)

    seconds, _ = time_trials(work, warmup=1, repeats=3, clock=lambda: now[0])
    assert seconds == [1.0, 2.0, 3.0] and len(calls) == 4
    out = summarize(seconds, n_images=10)
    assert out["batch_seconds"]["mean"] == 2.0 and out["batch_seconds"]["stdev"] == 1.0
    assert out["ms_per_image"] == 200.0 and out["images_per_second"] == 5.0


# ------------------------------------------------------- persistence, /metrics
def canonical_record(model, monkeypatch, tmp_path):
    """A tiny real record relabelled to the canonical size (computing 10,000 is not a unit test)."""
    monkeypatch.setattr(evaluation, "CANONICAL_N", 24)
    monkeypatch.setattr(evaluation, "CANONICAL_DDIM_STEPS", 4)
    monkeypatch.setattr(evaluation, "ISC_SPLITS", 2)
    monkeypatch.setattr(evaluation, "BASE_SEED", 0)
    record = run([model], tmp_path / model.family, small(base_seed=0))[0]
    assert record["canonical"]
    return record


class Recorder:
    """What migration 006 does, for the fake database."""

    def __init__(self, fake):
        self.fake, self.rows = fake, []

    def record(self, record):
        if any(r["id"] == record["evaluation_id"] for r in self.rows):
            return
        run_id = record["model"]["run_id"]
        self.rows.insert(0, {"id": record["evaluation_id"], "run_id": run_id,
                             "canonical": record["canonical"], "record": copy.deepcopy(record),
                             "recorded_at": self.fake.now()})
        if record["canonical"]:
            row = next(r for r in self.fake.tables["runs"] if r["id"] == run_id)
            row["fid"] = record["metrics"]["fid"]["value"]
            row["is_score"] = record["metrics"]["inception_score"]["value"]

    def read(self, run_ids):
        return [r for r in self.rows if r["run_id"] in run_ids]


def test_persistence_maps_to_the_right_run_and_metrics_reports_it(env, models, tmp_path, monkeypatch):  # noqa: F811
    store = Recorder(env.fake)
    monkeypatch.setattr(env.db, "record_evaluation", store.record)
    monkeypatch.setattr(env.db, "run_evaluations", store.read)
    before = env.client.get("/metrics").json()
    assert not before["comparison"]["comparable"] and before["history_available"]
    assert all(r["fid"]["status"] == "not evaluated" and r["evaluation"] is None for r in before["runs"])

    records = [canonical_record(m, monkeypatch, tmp_path) for m in models]
    for record in records:
        family = record["model"]["family"]
        out = evaluation.persist_record(record, env.db)
        assert out == {"run_id": env.run_ids[family], "evaluation_id": record["evaluation_id"], "promoted": True}
        evaluation.persist_record(record, env.db)  # safe to repeat
    assert len(store.rows) == 2

    after = env.client.get("/metrics").json()
    assert after["comparison"]["comparable"] and after["dataset_card"]["name"] == "MNIST"
    assert after["limitations"]
    for run_out in after["runs"]:
        record = next(r for r in records if r["model"]["family"] == run_out["model_family"])
        assert run_out["fid"]["value"] == record["metrics"]["fid"]["value"]
        assert run_out["evaluation"]["sampler"] == record["sampler"]
        assert run_out["inception_score"]["split_std"] == record["metrics"]["inception_score"]["split_std"]
        assert "rank-deficient" in run_out["fid"]["ci_unavailable_reason"]

    # a value on the run row that no stored protocol produced is not given one
    env.fake.tables["runs"][0]["fid"] = 123.0
    stale = next(r for r in env.client.get("/metrics").json()["runs"] if r["run_id"] == env.run_ids["vae"])
    assert stale["evaluation"] is None and len(stale["evaluation_history"]) == 1


def test_non_canonical_results_are_history_only_and_smoke_is_refused(env, models, tmp_path, monkeypatch):  # noqa: F811
    store = Recorder(env.fake)
    monkeypatch.setattr(env.db, "record_evaluation", store.record)
    other = run([models[1]], tmp_path)[0]
    assert evaluation.persist_record(other, env.db)["promoted"] is False
    assert env.fake.tables["runs"][1].get("fid") is None

    smoke = run([models[0]], tmp_path, small(smoke=True))[0]
    forged = {**other, "canonical": True}
    relabelled = copy.deepcopy(other)
    relabelled["sampler"]["steps"] = 50
    wrong_model = copy.deepcopy(other)
    wrong_model["model"]["checkpoint_sha256"] = "0" * 64
    for record in (smoke, forged, relabelled, wrong_model, {}):
        with pytest.raises(EvaluationError):
            evaluation.persist_record(record, env.db)
    assert len(store.rows) == 1


def test_metrics_still_answers_without_the_history_table(env, monkeypatch):  # noqa: F811
    def missing(run_ids):
        raise RuntimeError("relation run_evaluations does not exist")

    monkeypatch.setattr(env.db, "run_evaluations", missing)
    body = env.client.get("/metrics").json()
    assert body["history_available"] is False and len(body["runs"]) == 2


# ----------------------------------------------------------------------- API
def enable(monkeypatch, persist=False):
    monkeypatch.setenv("GENSTUDIO_ENABLE_EVALUATION", "true")
    monkeypatch.setenv("GENSTUDIO_EVAL_TOKEN", TOKEN)
    if persist:
        monkeypatch.setenv("GENSTUDIO_ENABLE_EVALUATION_PERSIST", "true")
    else:
        monkeypatch.delenv("GENSTUDIO_ENABLE_EVALUATION_PERSIST", raising=False)


def wait(client, job_id, headers):
    for _ in range(200):
        body = client.get(f"/evaluations/{job_id}", headers=headers).json()
        if body["status"] != "running":
            return body
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_evaluation_api_is_closed_by_default(env, monkeypatch):  # noqa: F811
    for name in ("GENSTUDIO_ENABLE_EVALUATION", "GENSTUDIO_EVAL_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    headers = {"Authorization": f"Bearer {TOKEN}"}
    assert env.client.post("/evaluations", json={}, headers=headers).status_code == 403
    enable(monkeypatch)
    monkeypatch.setenv("GENSTUDIO_EVAL_TOKEN", "short")
    assert env.client.post("/evaluations", json={}, headers={"Authorization": "Bearer short"}).status_code == 403
    enable(monkeypatch)
    for bad in ({}, {"Authorization": "Bearer " + "x" * 40}, {"Authorization": TOKEN}):
        response = env.client.post("/evaluations", json={}, headers=bad)
        assert response.status_code == 401 and TOKEN not in response.text


def test_evaluation_job_is_bounded_and_persists_only_when_allowed(env, monkeypatch):  # noqa: F811
    enable(monkeypatch)
    headers = {"Authorization": f"Bearer {TOKEN}"}
    release = threading.Event()
    record = {"evaluation_id": "e", "model": {}, "sampler": {}, "canonical": False, "smoke": True, "metrics": {}}

    def slow(models, settings, **kwargs):
        release.wait(5)
        return [record]

    monkeypatch.setattr(evaluation, "run_evaluation", slow)
    started = env.client.post("/evaluations", json={"smoke": True, "n_samples": 32}, headers=headers)
    assert started.status_code == 202 and started.json()["durable"] is False
    job_id = started.json()["job_id"]
    assert env.client.post("/evaluations", json={}, headers=headers).status_code == 409
    assert env.client.post("/sample_vae", json={}).status_code == 429  # shares the compute slot
    release.set()
    assert wait(env.client, job_id, headers)["status"] == "succeeded"
    assert env.client.post("/sample_vae", json={}).status_code == 200  # slot released
    assert env.client.post(f"/evaluations/{job_id}/persist", headers=headers).status_code == 403
    enable(monkeypatch, persist=True)
    refused = env.client.post(f"/evaluations/{job_id}/persist", headers=headers)  # smoke / malformed
    assert refused.status_code == 422 and refused.json()["detail"]["code"] == "not_persistable"
    assert env.client.get("/evaluations/unknown", headers=headers).status_code == 404


@pytest.mark.parametrize("error,status", [
    (EvaluationTimeout("too slow"), "timed_out"),
    (EvaluationError("no weights"), "failed"),
    (OSError("/private/path"), "failed"),
])
def test_evaluation_job_failures_release_the_slot_without_leaking(env, monkeypatch, error, status):  # noqa: F811
    enable(monkeypatch)
    headers = {"Authorization": f"Bearer {TOKEN}"}

    def boom(*args, **kwargs):
        raise error

    monkeypatch.setattr(evaluation, "run_evaluation", boom)
    job_id = env.client.post("/evaluations", json={}, headers=headers).json()["job_id"]
    body = wait(env.client, job_id, headers)
    assert body["status"] == status and "/private/path" not in json.dumps(body)
    for _ in range(100):
        if env.client.post("/sample_vae", json={}).status_code == 200:
            return
        time.sleep(0.02)
    raise AssertionError("compute slot was not released")


def test_png_quantisation_matches_served_images():
    x = torch.rand(1, 28, 28, generator=torch.Generator().manual_seed(1))
    assert _pixels(png_bytes(x)) == evaluation.to_uint8_rgb(x[None])[0, 0].numpy().tobytes()


def test_metrics_attaches_protocol_after_postgrest_float_rounding(env, models, tmp_path, monkeypatch):
    """Regression: real /metrics response rounded float columns but not JSONB."""
    store = Recorder(env.fake)
    monkeypatch.setattr(env.db, "record_evaluation", store.record)
    monkeypatch.setattr(env.db, "run_evaluations", store.read)
    values = {
        "vae": (21.251986032456756, 2.107169393641395, 21.2519860324568, 2.10716939364139),
        "ddpm": (5.086890836627219, 2.0813415317998896, 5.08689083662722, 2.08134153179989),
    }
    for model in models:
        record = canonical_record(model, monkeypatch, tmp_path)
        fid, score, rounded_fid, rounded_score = values[model.family]
        record["metrics"]["fid"]["value"] = fid
        record["metrics"]["inception_score"]["value"] = score
        evaluation.persist_record(record, env.db)
        row = next(r for r in env.fake.tables["runs"] if r["id"] == env.run_ids[model.family])
        row.update(fid=rounded_fid, is_score=rounded_score)

    body = env.client.get("/metrics").json()
    assert body["comparison"]["comparable"]
    for row in body["runs"]:
        assert row["evaluation"] is not None
        assert row["evaluation"]["timing"] is None
        assert row["inception_score"]["ci_method"] is not None

    # A genuinely changed score must still lose its metadata association.
    env.fake.tables["runs"][0]["fid"] += 0.001
    body = env.client.get("/metrics").json()
    assert not body["comparison"]["comparable"]


@pytest.mark.parametrize("left,right", [(None, 1.0), (1.0, None), (True, 1.0),
                                           (float("nan"), 1.0), (float("inf"), float("inf"))])
def test_metric_metadata_match_rejects_invalid_numbers(left, right):
    from api.genstudio import _same_stored_metric
    assert not _same_stored_metric(left, right)
