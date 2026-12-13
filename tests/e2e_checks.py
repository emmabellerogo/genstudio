"""The assertions of the end-to-end check, independent of which backend it runs on.

``tests/test_live_e2e.py`` runs them against real checkpoints and Supabase (opt-in);
the ordinary suite runs them against tiny models and a fake database.
"""
from __future__ import annotations

import base64
import hashlib
import io

from PIL import Image

from api.provenance import key_id_for, sha256_hex, verify_envelope
from api.sample_log import get_sample_audit, verify_sample_audit
from api.thumbnails import check_thumbnail_b64

REQUESTS = {
    "vae": ("/sample_vae", {"batch_size": 2, "seed": 1234}),
    "ddpm": ("/sample_ddpm", {"batch_size": 2, "seed": 1234, "sampler": "ddim", "steps": 10}),
}


def _ok(response) -> dict:
    assert response.status_code == 200, f"{response.status_code}: {response.text[:500]}"
    return response.json()


def run_e2e_checks(client, trusted_key, expected: dict, audit_client) -> list[str]:
    """Sample both models and check every stored trace. Writes 4 permanent samples.

    ``trusted_key`` must come from somewhere other than the server under test;
    ``expected`` is ``{family: (run_id, checkpoint_sha256)}`` computed by the caller.
    """
    ready = client.get("/readyz")
    assert ready.status_code == 200, f"not ready, nothing was written: {ready.text}"
    key_id = key_id_for(trusted_key)
    assert _ok(client.get("/public-key"))["key_id"] == key_id, "server signs with a different key"

    made = {}
    for family, (path, request) in REQUESTS.items():
        body = _ok(client.post(path, json=request))
        run_id, checkpoint = expected[family]
        assert (body["run_id"], body["checkpoint_sha256"], body["key_id"]) == (run_id, checkpoint, key_id)
        assert len(body["samples"]) == request["batch_size"]
        for offset, sample in enumerate(body["samples"]):
            png = base64.b64decode(sample["image_png"])
            with Image.open(io.BytesIO(png)) as image:
                assert (image.format, image.size) == ("PNG", (28, 28))
            assert sample["sha256"] == hashlib.sha256(png).hexdigest()
            assert sample["seed"] == request["seed"] + offset

            envelope = _ok(client.get(sample["provenance_url"]))
            manifest = verify_envelope(envelope, trusted_key, png).manifest
            assert (manifest.sample_id, manifest.run_id) == (sample["sample_id"], run_id)
            assert (manifest.model.family, manifest.model.checkpoint_sha256) == (family, checkpoint)
            assert (manifest.dataset, manifest.seed) == ("mnist", sample["seed"])
            verify_sample_audit(get_sample_audit(sample["sample_id"], audit_client), trusted_key, png)
            made[sample["sample_id"]] = (family, sample["sha256"], manifest)

    page = _ok(client.get("/samples", params={"limit": 100}))
    listed = {item["sample_id"]: item for item in page["items"]}
    assert set(made) <= set(listed), "new samples are missing from /samples"
    for sample_id, (family, image_hash, manifest) in made.items():
        item = listed[sample_id]
        run_id, checkpoint = expected[family]
        assert (item["run_id"], item["sample_hash"]) == (run_id, image_hash)
        assert item["run"] and item["run"]["model_family"] == family, "run join missing"
        assert item["manifest"], "manifest join missing"
        assert (item["manifest"]["key_id"], item["manifest"]["checkpoint_sha256"]) == (key_id, checkpoint)
        assert sha256_hex(check_thumbnail_b64(item["thumbnail_b64"])) == manifest.thumbnail.sha256

    missing = client.get("/provenance/00000000-0000-0000-0000-000000000000")
    assert missing.status_code == 404
    return list(made)
