"""Offline resource/provisioning contract tests; no network or real models."""
from unittest.mock import Mock

import pytest

from api import prepare_evaluation_assets
from api.evaluation_api import EvaluationRequest, hosted_settings
from api.genstudio import ApiError


def test_disabled_build_provisioning_does_not_download(monkeypatch):
    monkeypatch.delenv("GENSTUDIO_ENABLE_EVALUATION", raising=False)
    prepare = Mock()
    monkeypatch.setattr(prepare_evaluation_assets, "prepare", prepare)
    prepare_evaluation_assets.main(["--if-enabled"])
    prepare.assert_not_called()


def test_explicit_enabled_provisioning_calls_prepare(monkeypatch):
    monkeypatch.setenv("GENSTUDIO_ENABLE_EVALUATION", "true")
    prepare = Mock()
    monkeypatch.setattr(prepare_evaluation_assets, "prepare", prepare)
    prepare_evaluation_assets.main(["--if-enabled"])
    prepare.assert_called_once_with()


def test_hosted_limits_reject_large_job_before_start(monkeypatch):
    monkeypatch.setenv("GENSTUDIO_EVAL_MAX_SAMPLES", "64")
    with pytest.raises(ApiError) as err:
        hosted_settings(EvaluationRequest(n_samples=10000))
    assert err.value.status == 422
    assert err.value.detail["code"] == "evaluation_resource_limit"


def test_hosted_batches_and_bootstrap_limits_are_explicit(monkeypatch):
    monkeypatch.setenv("GENSTUDIO_EVAL_MAX_SAMPLES", "64")
    monkeypatch.setenv("GENSTUDIO_EVAL_MAX_IS_BOOTSTRAP", "0")
    monkeypatch.setenv("GENSTUDIO_EVAL_MAX_FID_BOOTSTRAP", "0")
    monkeypatch.setenv("GENSTUDIO_EVAL_GENERATION_BATCH", "8")
    monkeypatch.setenv("GENSTUDIO_EVAL_FEATURE_BATCH", "1")
    config = hosted_settings(EvaluationRequest(n_samples=32, smoke=True, bootstrap=0))
    assert config.feature_batch == 1 and config.generation_batch == 8
    with pytest.raises(ApiError):
        hosted_settings(EvaluationRequest(n_samples=32, smoke=True, bootstrap=2))


def test_invalid_hosted_configuration_fails_closed(monkeypatch):
    monkeypatch.setenv("GENSTUDIO_EVAL_FEATURE_BATCH", "0")
    with pytest.raises(ApiError) as err:
        hosted_settings(EvaluationRequest(n_samples=32, smoke=True, bootstrap=0))
    assert err.value.status == 503
