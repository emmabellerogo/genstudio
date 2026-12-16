"""One bounded smoke evaluation against the hosted, protected evaluator.

    python3 scripts/hosted_smoke.py --expect-sha <deployed commit>

Standard library only. The token is read from a hidden prompt and is never
printed, saved or put on the command line. This client never calls the persist
route, so it cannot change stored metrics. A 32-image smoke run only shows that
the hosted evaluator executes; it is not a quality result.

The job ID is kept under artifacts/ (git-ignored). Running the command again
resumes that job instead of starting a second one.
"""
from __future__ import annotations

import argparse
import getpass
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "artifacts" / "hosted_smoke"
STATE = OUT_DIR / "job.json"
DEFAULT_URL = "https://genstudio-api-swlr.onrender.com"
BODY = {"families": ["vae", "ddpm"], "n_samples": 32, "smoke": True, "bootstrap": 0, "fid_bootstrap": 0}
POLL_SECONDS = 10
MAX_WAIT_SECONDS = 35 * 60  # the server's own limit is 30 minutes
MAX_OUTAGE_SECONDS = 5 * 60


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # never forward the token elsewhere
        return None


_opener = urllib.request.build_opener(_NoRedirect)


def call(url: str, token: str | None = None, body: dict | None = None) -> tuple[int, dict]:
    """``(status, JSON object)``; status 0 means no HTTP response arrived."""
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode()
    try:
        with _opener.open(urllib.request.Request(url, data=data, headers=headers), timeout=60) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as exc:
        status, raw = exc.code, exc.read()
    except (OSError, ValueError) as exc:
        return 0, {"error": type(exc).__name__}
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = None
    return status, parsed if isinstance(parsed, dict) else {"error": "response was not a JSON object"}


def stop(message: str) -> None:
    sys.exit(f"STOPPED: {message}")


def wake(base: str) -> str:
    """Wait out a Free-instance cold start and return the deployed commit."""
    print(f"Waiting for {base} ...", flush=True)
    for _ in range(18):
        status, info = call(f"{base}/version")
        if status == 200:
            return str(info.get("git_sha", "unknown"))
        print(f"not ready (HTTP {status}: {info.get('error', 'no detail')})", flush=True)
        time.sleep(POLL_SECONDS)
    stop("the API did not answer /version; check the Render service and the error above")


def start(base: str, token: str, sha: str) -> str:
    status, reply = call(f"{base}/evaluations", token, BODY)
    if status == 202 and reply.get("job_id"):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps({"url": base, "job_id": reply["job_id"], "git_sha": sha}))
        print(f"Started job {reply['job_id']}", flush=True)
        return reply["job_id"]
    if status == 409:
        stop("an evaluation is already running on the server; no second job was started")
    if status in (0, 502, 503, 504):
        stop(f"no confirmation from the server (HTTP {status}): {json.dumps(reply)}. "
             "A job may or may not have started; check Render logs before running again")
    stop(f"the server rejected the request (HTTP {status}): {json.dumps(reply)}")


def saved_job(base: str) -> str | None:
    try:
        state = json.loads(STATE.read_text())
        return state["job_id"] if state["url"] == base else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def poll(base: str, token: str, job_id: str) -> dict:
    began = time.monotonic()
    outage_began = None
    while time.monotonic() - began < MAX_WAIT_SECONDS:
        status, job = call(f"{base}/evaluations/{job_id}", token)
        elapsed = int(time.monotonic() - began)
        if status == 200:
            outage_began = None
            print(f"[{elapsed:4d}s] {job.get('status')}: {job.get('progress')}", flush=True)
            if job.get("status") != "running":
                return job
        elif status == 404:
            STATE.unlink(missing_ok=True)
            stop("the job no longer exists, so the server restarted. Check Render Events for "
                 "'Ran out of memory' before running again")
        elif status in (401, 403):
            stop(f"not authorised (HTTP {status}); check the token and GENSTUDIO_ENABLE_EVALUATION")
        else:
            outage_began = outage_began or time.monotonic()
            print(f"[{elapsed:4d}s] no usable reply (HTTP {status}); retrying", flush=True)
            if time.monotonic() - outage_began > MAX_OUTAGE_SECONDS:
                stop("the server stayed unreachable; check Render Events, then run again to resume")
        time.sleep(POLL_SECONDS)
    stop("still not finished; run the same command again to resume watching this job")


def registered_checkpoints() -> dict:
    """``{family: sha256}`` from the committed checksum file."""
    found = {}
    for line in (REPO_ROOT / "models" / "SHA256SUMS").read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            found[Path(parts[1].lstrip("*")).parent.name] = parts[0]
    return found


def check_results(job: dict) -> None:
    results = job.get("results") or []
    if sorted(r.get("model", {}).get("family", "") for r in results) != ["ddpm", "vae"]:
        stop("the job succeeded but did not return exactly one VAE and one DDPM result")
    expected = registered_checkpoints()
    for result in results:
        model, metrics = result["model"], result["metrics"]
        family = model["family"]
        if result.get("smoke") is not True or result.get("canonical") is not False:
            stop(f"{family}: the result is not labelled smoke and non-canonical")
        matches = model.get("checkpoint_sha256") == expected.get(family)
        print(f"{family}: run {model.get('run_id')}, checkpoint {'matches' if matches else 'DOES NOT MATCH'} "
              f"models/SHA256SUMS; smoke FID {metrics['fid']['value']:.4f}, "
              f"IS {metrics['inception_score']['value']:.4f} (32 images, not a quality result)")
        if not matches:
            stop(f"{family}: the deployed checkpoint is not the registered one")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--expect-sha", help="abort unless the API reports this commit")
    args = parser.parse_args(argv)
    base = args.url.rstrip("/")
    if not base.startswith("https://"):
        stop("the URL must use https")

    sha = wake(base)
    print(f"Deployed commit: {sha}")
    if args.expect_sha and (len(args.expect_sha) < 7 or not args.expect_sha.startswith(sha)):
        stop(f"expected commit {args.expect_sha}; wait for the Render deploy to finish")

    token = getpass.getpass("Evaluation token (hidden): ").strip()
    if len(token) < 32:
        stop("the token must be at least 32 characters")

    job_id = saved_job(base)
    if job_id:
        status, _ = call(f"{base}/evaluations/{job_id}", token)
        if status == 404:
            print(f"Earlier job {job_id} is gone (server restarted); starting a new one.")
            job_id = None
        else:
            print(f"Resuming job {job_id}")
    job = poll(base, token, job_id or start(base, token, sha))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    evidence = OUT_DIR / f"result_{job['job_id']}.json"
    evidence.write_text(json.dumps({"api_git_sha": sha, "request": BODY, "job": job}, indent=2))
    STATE.unlink(missing_ok=True)
    print(f"Saved: {evidence}")
    if job.get("status") != "succeeded":
        stop(f"job {job.get('status')}: {job.get('error')}")
    check_results(job)
    print("COMPLETED: hosted evaluator finished. Nothing was written to the database.")


if __name__ == "__main__":
    main()
