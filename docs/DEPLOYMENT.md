# Deployment

Three tiers: Supabase (migrations 001-006 applied by the student; the 007 grant was applied manually), Render (API) and
Streamlit Community Cloud (UI). Secrets are typed into each dashboard, never
committed. The model checkpoints are committed under `models/`; the Render build
fails if their SHA-256 differs from `models/SHA256SUMS`.

## 1. Commit and push

```bash
git add -A
git status        # .env, keys/ and secrets.toml must NOT be listed
git commit -m "Prepare deployment: UI, evaluation, checkpoints, Render config"
git push origin main
```

## 2. Render

1. <https://dashboard.render.com> -> New -> Blueprint -> connect the GitHub
   repository (grant Render access to it, it is private) -> branch `main`.
2. Enter the three secrets when asked:
   - `SUPABASE_URL`: Supabase dashboard -> Project Settings -> API.
   - `SUPABASE_SERVICE_KEY`: the service-role (secret) key from the same place.
   - `PROVENANCE_PRIVATE_KEY`: run `pbcopy < keys/provenance_ed25519_private.pem`,
     then paste. It must be the same key that signed the existing samples.
3. Apply. When it is live, open `https://<service>.onrender.com/readyz`. Expected:
   `"ready": true` with `database`, `signing`, `vae` and `ddpm` all `ok`.

The free service sleeps when idle; the first request can take about a minute.

## 3. Streamlit Community Cloud

1. <https://share.streamlit.io> -> Create app -> from GitHub: this repository,
   branch `main`, main file path `ui/app.py`.
2. Advanced settings: Python **3.11**, and paste these secrets:

```toml
API_URL = "https://<service>.onrender.com"
SUPABASE_URL = "https://<project-ref>.supabase.co"
SUPABASE_ANON_KEY = "<anon / publishable key, never the service key>"
PROVENANCE_PUBLIC_KEY = """
<contents of keys/provenance_ed25519_public.pem>
"""
```

   (`pbcopy < keys/provenance_ed25519_public.pem` copies the public key.)
3. Deploy. Apps from private repositories may start as private: under the app's
   sharing settings, make it viewable by whoever must grade it.

## 4. Check the live app

Generate a few samples on both sampling tabs, open one in Sample Audit and confirm
it says the signature is verified. Then add the URLs to the README.

## Protected evaluator on Render — hosted run not yet completed

The brief requires an evaluator behind FastAPI on Render. Render deployed
successfully with the official MNIST and pinned Inception assets, and an
authenticated smoke evaluation (both families, 32 images each, `bootstrap=0`,
`fid_bootstrap=0`) was accepted. Render then reported
`Ran out of memory (used over 512MB)`. The restart erased the job record, so
**the hosted evaluator has not completed**. The existing local results do not
prove hosted computation works.

**Current budget and outcome.** Paid hosting is outside the project budget. The memory-reduced version passed 36 focused evaluation/data tests, was committed as `14818ea`, deployed and exercised using `scripts/hosted_smoke.py`. The attempt again exceeded 512 MB at 2:55 PM MST on December 16. Emma then set `GENSTUDIO_ENABLE_EVALUATION=false`; build logs confirmed it was disabled and the service returned Live with `/livez` 200. No further evaluator retries are planned on this configuration. This remains an unmet requirement, not successful hosted evaluation.

The standard-library smoke client reads a hidden token, starts or resumes a bounded job, saves evidence under ignored `artifacts/hosted_smoke/`, and never persists. It was used for the failed second attempt; it did not obtain successful checkpoint/metric results.

The following settings describe the protected evaluator for reference; **they are not instructions to re-enable it on the current 512 MB instance**.

Settings required for a protected hosted smoke check:

1. In Render Environment, add `GENSTUDIO_ENABLE_EVALUATION=true` and a new
   `GENSTUDIO_EVAL_TOKEN` of at least 32 random characters. Keep it only in the
   API secret settings and your private local configuration, never in Streamlit,
   Git, screenshots, or chat.
2. Leave `GENSTUDIO_ENABLE_EVALUATION_PERSIST` unset. A smoke result must not
   replace the final persisted scores.
3. Rebuild/deploy. The build now invokes
   `python -m api.prepare_evaluation_assets --if-enabled`. Only when enabled,
   this downloads the hash-verified official Inception release and the official
   MNIST cache; it does not train, evaluate, read keys, or write a database.
   A normal disabled build downloads neither asset. A plain restart does not
   provision missing assets; use a build.
4. Keep the blueprint smoke limits initially: max samples 64, IS/FID bootstrap
   caps 0, generation batch 8, feature batch 1, timeout 1800 seconds. These are
   cooperative work limits, not process-level memory enforcement.
5. Send `POST /evaluations` with a private `Authorization: Bearer ...` header
   and body `{"families":["vae","ddpm"],"n_samples":32,"smoke":true,
   "bootstrap":0,"fid_bootstrap":0}`. A successful acceptance is HTTP 202,
   with `job_id`. Poll authenticated `GET /evaluations/{job_id}` until it says
   `succeeded`, `failed`, or `timed_out`. Do not paste the bearer token into chat.
6. Save the status/result evidence with device, count, sampler and smoke label.
   A 32-image run proves the evaluator executes; it is not the final quality
   comparison. Do not call its persistence endpoint.

Jobs are in-process, not durable. Evaluation holds the same compute slot as
sampling, so the public demo returns a retryable busy response during the job.
Avoid starting it while recording the video. A restart loses job state and
Render's filesystem must not be treated as permanent artifact storage.

For full hosted evaluation, explicitly increase the sample and bootstrap caps,
choose an adequate resource budget and timeout, and measure on that host. The
original 10,000-image results are already persisted; no repeat is required just
to display them. Whether a hosted smoke demonstration plus those final local
results satisfies the architecture is for the instructor to assess.

Legacy write routes remain disabled. Migration 006 has been applied and the
student persisted canonical results for runs 2 and 4 (run 3 is retained as
history). On December 16, Emma supplied deployed UI evidence for the run-2/run-4
comparison table read through `/metrics` and the 32-per-model gallery. Run 4
still has no matched local sampling-speed measurement. The brief's evaluator requirement is separate from that
read-only endpoint.
