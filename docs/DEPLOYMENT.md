# Deployment

Three tiers: Supabase (already set up, migrations 001-005), Render (API) and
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

## Not included, on purpose

- `GENSTUDIO_ENABLE_EVALUATION*` and `GENSTUDIO_EVAL_TOKEN`: the evaluator stays
  in the code but is disabled. Run `python -m api.evaluate` locally.
- `GENSTUDIO_ENABLE_LEGACY_WRITES`: the template routes return 403.
- Migration `006_evaluations.sql`: only needed before storing FID/IS. `/metrics`
  says "not evaluated" until then.
