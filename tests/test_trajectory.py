"""The denoising frames returned by /sample_ddpm. Offline: tiny model, fake database."""
from __future__ import annotations

import base64

from tests.test_genstudio_api import _assert_audited, _ok, env  # noqa: F401


def test_frames_come_from_the_signed_run_and_are_not_stored(env):  # noqa: F811
    request = {"seed": 5, "steps": 10, "eta": 1.0, "sampler": "ddim"}
    plain = _ok(env.client.post("/sample_ddpm", json=request))["samples"][0]
    body = _ok(env.client.post("/sample_ddpm", json={**request, "trajectory_frames": 4}))
    sample = body["samples"][0]
    frames = sample["trajectory"]

    assert plain["trajectory"] is None
    assert sample["image_png"] == plain["image_png"]  # recording changes nothing
    assert frames[-1]["timestep"] == "final" and frames[-1]["x0_pred_png"] == sample["image_png"]
    steps = [f["timestep"] for f in frames[:-1]]
    assert len(steps) == 4 and steps == sorted(steps, reverse=True)
    assert all(base64.b64decode(f["x_t_png"]).startswith(b"\x89PNG") for f in frames)
    _assert_audited(env, body)
    assert len(env.fake.tables["samples"]) == 2  # one row per sample, none per frame


def test_frames_are_limited_to_one_image(env):  # noqa: F811
    for bad in ({"batch_size": 2, "trajectory_frames": 4}, {"trajectory_frames": 1}, {"trajectory_frames": 21}):
        assert env.client.post("/sample_ddpm", json=bad).status_code == 422
    assert env.fake.tables["samples"] == []
