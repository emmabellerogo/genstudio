"""Offline guards for evidence integrity; no actual metric execution or network."""
import hashlib

import pytest

from scripts.reproduce_metrics import verify_files


def test_metric_evidence_detects_changed_content(tmp_path):
    path = tmp_path / "sample.bin"
    path.write_bytes(b"original")
    manifest = {"files": {path.name: {"bytes": 8, "sha256": hashlib.sha256(b"original").hexdigest()}}}
    verify_files(tmp_path, manifest)
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="hash/size mismatch"):
        verify_files(tmp_path, manifest)


def test_metric_evidence_rejects_path_traversal(tmp_path):
    manifest = {"files": {"../outside": {"bytes": 1, "sha256": "unused"}}}
    with pytest.raises(ValueError, match="invalid evidence filename"):
        verify_files(tmp_path, manifest)


def test_separate_ddpm_source_does_not_replace_vae_source(tmp_path):
    from scripts.reproduce_metrics import source_for_family
    original, continuation = tmp_path / "original", tmp_path / "continuation"
    assert source_for_family(original, "vae", continuation) == original
    assert source_for_family(original, "ddpm", continuation) == continuation
    assert source_for_family(original, "ddpm") == original
    with pytest.raises(ValueError, match="unknown model"):
        source_for_family(original, "gan", continuation)
