"""Offline tests: manifest schema, canonical bytes, signing, verification, keys."""
from __future__ import annotations

import base64
import copy
import json
import stat

import pytest

from api import signing_keys
from api.provenance import (
    ImageMismatchError,
    ManifestError,
    SignatureError,
    UntrustedKeyError,
    build_payload,
    canonical_json,
    ddpm_settings,
    parse_envelope,
    sha256_hex,
    sign_manifest,
    vae_settings,
    verify_envelope,
)
from api.sample_log import prepare_sample
from tests.audit_helpers import new_signer, png, sample_kwargs


@pytest.fixture(scope="module")
def signer():
    return new_signer()


@pytest.fixture
def envelope(signer):
    return prepare_sample(signer=signer, **sample_kwargs()).signed_manifest


def _ddpm(steps=5, eta=0.0, total=10):
    from api.mnist_ddpm import DDPMConfig, DiffusionSchedule, sample_images

    result = sample_images(
        lambda x, t: x * 0, DiffusionSchedule(DDPMConfig(timesteps=total)), 1, steps=steps, eta=eta, seed=3
    )
    return ddpm_settings(result.metadata, weights="ema", torch_version="2.4.1")


# ------------------------------------------------------------ happy path
def test_sign_then_verify_with_image_and_json_round_trip(signer, envelope):
    reloaded = parse_envelope(json.dumps(envelope, indent=4))
    result = verify_envelope(reloaded, signer.public_key, png(10))
    assert result.image_checked and result.key_id == signer.key_id
    assert result.manifest.image.sha256 == sha256_hex(png(10))
    assert result.manifest.image.hash_input == "exact_png_file_bytes_before_base64"
    assert verify_envelope(envelope, {signer.key_id: signer.public_key}).image_checked is False


@pytest.mark.parametrize("steps,eta,sampler", [(5, 0.0, "ddim"), (10, 1.0, "ddpm_ancestral")])
def test_ddpm_settings_from_real_sampler_metadata(signer, steps, eta, sampler):
    record = prepare_sample(signer=signer, **sample_kwargs(generation=_ddpm(steps, eta)))
    generation = verify_envelope(record.signed_manifest, signer.public_key).manifest.generation
    assert (generation.sampler, generation.steps, generation.eta) == (sampler, steps, repr(eta))
    assert generation.weights == "ema"
    assert len(generation.timesteps) == steps and generation.timesteps[0] == 9
    assert generation.timestep_selection.startswith("uniform")


def test_supplied_latent_is_recorded_as_strings(signer):
    settings = vae_settings(latent_dim=3, z=[0.1, -0.0, 1e-7], torch_version="2.4.1")
    assert settings["z"] == ["0.1", "0.0", "1e-07"]
    record = prepare_sample(signer=signer, **sample_kwargs(generation=settings))
    verify_envelope(record.signed_manifest, signer.public_key)


def test_canonical_bytes_ignore_key_order():
    assert canonical_json({"b": 1, "a": [True, "é"]}) == b'{"a":[true,"\\u00e9"],"b":1}'


# ------------------------------------------------------------ tampering and keys
def _walk(node, path=()):
    """Every leaf path in the payload."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _walk(value, path + (key,))
    else:
        yield path


def _altered(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    return value[::-1] if value != value[::-1] else value + "0"


def test_altering_any_payload_field_is_rejected(signer, envelope):
    paths = list(_walk(envelope["payload"]))
    assert len(paths) > 15
    for path in paths:
        bad = copy.deepcopy(envelope)
        node = bad["payload"]
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = _altered(node[path[-1]])
        with pytest.raises((ManifestError, SignatureError)):
            verify_envelope(bad, signer.public_key)


def test_altered_signature_is_rejected(signer, envelope):
    raw = bytearray(base64.b64decode(envelope["signature"]))
    raw[0] ^= 1
    for bad_signature in (base64.b64encode(bytes(raw)).decode(), "!!!", "", 5):
        with pytest.raises(SignatureError):
            verify_envelope({**envelope, "signature": bad_signature}, signer.public_key)


def test_wrong_trusted_key_is_rejected(signer, envelope):
    other = new_signer()
    for trusted in (other.public_key, {}, {other.key_id: other.public_key}, {signer.key_id: other.public_key}):
        with pytest.raises(UntrustedKeyError):
            verify_envelope(envelope, trusted)


def test_resigning_by_an_attacker_is_not_trusted(signer, envelope):
    attacker = new_signer()
    payload = {k: v for k, v in envelope["payload"].items() if k not in ("key_id", "signature_alg")}
    forged = sign_manifest({**payload, "seed": 999}, attacker)
    with pytest.raises(UntrustedKeyError):
        verify_envelope(forged, signer.public_key)


def test_envelope_key_cannot_smuggle_trust(signer, envelope):
    with pytest.raises(ManifestError):
        verify_envelope({**envelope, "public_key": "..."}, signer.public_key)
    with pytest.raises(ManifestError):
        verify_envelope({**envelope, "key_id": new_signer().key_id}, signer.public_key)


def test_changed_png_bytes_are_rejected(signer, envelope):
    for bad in (png(11), png(10) + b"\x00", base64.b64encode(png(10))):
        with pytest.raises(ImageMismatchError):
            verify_envelope(envelope, signer.public_key, bad)


# ------------------------------------------------------------ malformed input
def _payload(**changes):
    base = build_payload(
        sample_id="00000000-0000-4000-8000-000000000001",
        run_id=1,
        checkpoint_sha256="cd" * 32,
        dataset="mnist",
        seed=1,
        generation=vae_settings(latent_dim=2, torch_version="2.4.1"),
        png_bytes=png(),
        thumbnail_png=png(),
    )
    for dotted, value in changes.items():
        *parents, leaf = dotted.split("__")
        node = base
        for key in parents:
            node = node[key]
        node[leaf] = value
    return base


@pytest.mark.parametrize(
    "changes",
    [
        {"seed": 1.0},
        {"seed": float("nan")},
        {"seed": float("inf")},
        {"seed": None},
        {"seed": True},
        {"seed": "1"},
        {"seed": -1},
        {"seed": 2**53},
        {"run_id": 0},
        {"sample_id": "00000000-0000-4000-8000-00000000000A"},
        {"sample_id": "not-a-uuid"},
        {"model__checkpoint_sha256": "CD" * 32},
        {"model__family": "ddpm"},  # settings are VAE settings
        {"model__family": "gan"},
        {"dataset": "has space"},
        {"dataset": "mnist\x00"},
        {"generation__z": ["0.5", "0.5"]},  # z with a prior draw
        {"generation__batch_index": 1},
        {"generation__extra": "x"},
        {"image__hash_input": "base64"},
        {"created_at": "2026-13-01T00:00:00.000000Z"},
        {"manifest_version": 2},
        {"unexpected": "field"},
    ],
)
def test_malformed_manifests_cannot_be_signed(signer, changes):
    with pytest.raises(ManifestError):
        sign_manifest(_payload(**changes), signer)


@pytest.mark.parametrize(
    "changes",
    [
        {"generation__eta": "0"},  # not the canonical float string
        {"generation__eta": "-0.0"},
        {"generation__eta": "nan"},
        {"generation__eta": "2.0"},
        {"generation__eta": 0},
        {"generation__steps": 4},
        {"generation__timesteps": [9, 7, 7, 2, 0]},
        {"generation__sampler": "ddpm_ancestral"},
        {"generation__weights": "best"},
    ],
)
def test_malformed_ddpm_settings_are_rejected(signer, changes):
    payload = _payload(generation=_ddpm())
    payload["model"]["family"] = "ddpm"
    sign_manifest(copy.deepcopy(payload), signer)  # valid before the change
    for dotted, value in changes.items():
        payload["generation"][dotted.split("__")[1]] = value
    with pytest.raises(ManifestError):
        sign_manifest(payload, signer)


def test_non_finite_latent_is_rejected():
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ManifestError):
            vae_settings(latent_dim=1, z=[bad], torch_version="2.4.1")


@pytest.mark.parametrize(
    "text",
    ['{"a":1,"a":2}', '{"a":1.5}', '{"a":NaN}', '{"a":Infinity}', "[1]", "{", ""],
)
def test_parse_envelope_rejects_ambiguous_json(text):
    with pytest.raises(ManifestError):
        parse_envelope(text)


def test_naive_timestamp_and_non_png_are_rejected(signer):
    from datetime import datetime

    with pytest.raises(ManifestError):
        prepare_sample(signer=signer, **sample_kwargs(created_at=datetime(2026, 1, 1)))
    with pytest.raises(ValueError):
        prepare_sample(signer=signer, **sample_kwargs(png_bytes=b"GIF89a"))


# ------------------------------------------------------------ key management
def test_generate_load_and_refuse_overwrite(tmp_path):
    private_path, public_path, key_id = signing_keys.generate_keypair(tmp_path / "keys")
    assert stat.S_IMODE(private_path.stat().st_mode) == 0o600
    before = private_path.read_bytes()
    with pytest.raises(signing_keys.SigningConfigError, match="refusing to overwrite"):
        signing_keys.generate_keypair(tmp_path / "keys")
    private_path_backup = private_path.read_bytes()
    public_path.unlink()  # one leftover file is still enough to refuse
    with pytest.raises(signing_keys.SigningConfigError):
        signing_keys.generate_keypair(tmp_path / "keys")
    assert before == private_path_backup and not public_path.exists()

    from_file = signing_keys.load_signer({signing_keys.PRIVATE_KEY_FILE_ENV: str(private_path)})
    from_text = signing_keys.load_signer({signing_keys.PRIVATE_KEY_ENV: before.decode()})
    assert from_file.key_id == from_text.key_id == key_id
    assert "PRIVATE" not in repr(from_file)


def test_cli_prints_no_private_material(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(signing_keys, "DEFAULT_KEY_DIR", tmp_path)
    signing_keys.main(["generate"])
    out = capsys.readouterr().out
    secret_line = (tmp_path / signing_keys.PRIVATE_NAME).read_text().splitlines()[1]
    assert "key_id: " in out and "BEGIN" not in out and secret_line not in out
    public = signing_keys.load_public_key(tmp_path / signing_keys.PUBLIC_NAME)
    assert public is not None
    with pytest.raises(SystemExit):
        signing_keys.main(["generate"])


@pytest.mark.parametrize(
    "environ",
    [
        {},
        {"PROVENANCE_PRIVATE_KEY": "secret-garbage"},
        {"PROVENANCE_PRIVATE_KEY_FILE": "/nonexistent/key.pem"},
        {"PROVENANCE_PRIVATE_KEY": "x", "PROVENANCE_PRIVATE_KEY_FILE": "y"},
    ],
)
def test_missing_or_bad_signing_config_fails_clearly(environ):
    with pytest.raises(signing_keys.SigningConfigError) as caught:
        signing_keys.load_signer(environ)
    assert "secret-garbage" not in str(caught.value)


def test_prepare_without_configuration_never_returns_unsigned_output(monkeypatch):
    monkeypatch.delenv(signing_keys.PRIVATE_KEY_ENV, raising=False)
    monkeypatch.delenv(signing_keys.PRIVATE_KEY_FILE_ENV, raising=False)
    with pytest.raises(signing_keys.SigningConfigError):
        prepare_sample(**sample_kwargs())
