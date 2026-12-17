# GenStudio: a generative sampling service with a provenance story

A VAE (20-D latent) and a DDPM trained on MNIST, served by a FastAPI service that
signs a provenance manifest for every generated sample and logs it to Supabase.
A Streamlit app samples both models, compares them and audits any past sample.

## Live deployment URLs

| Tier | Platform | URL |
|------|----------|-----|
| **UI** | Streamlit Community Cloud | [Open GenStudio](https://genstudio-rnbt8kvovaiwktc6nqzjwe.streamlit.app/) |
| **API** | Render | [API documentation](https://genstudio-api-swlr.onrender.com/docs) |
| **Data** | Supabase | Project reference: `fwnnwaibvccpddaccrri` |

GitHub: [emmabellerogo/genstudio](https://github.com/emmabellerogo/genstudio).

## Submission links

- [Engineering report](#engineering-report): engineering analysis, ethical reflection and Christian-worldview discussion (AI assistance disclosed).
- [Individual presentation — Emma Rogoveanu (Loom)](https://www.loom.com/share/05e8b448a2074400bea55057b7b1c73e). Student-supplied recording link; duration, playback and grader access still need confirmation.
- [Individual contribution evidence and task list](docs/CONTRIBUTIONS.md).
- [AI-use documentation](docs/AI_USE_DOCUMENTATION.md) and [activity log](docs/AI_ACTIVITY_LOG.md).

## Recorded results and verification

| Model | FID (95% interval), lower is better | Inception Score (95% interval) |
|---|---|---|
| VAE (run 2) | 21.2520 [20.6870, 21.8170] | 2.1072 [2.0866, 2.1277] |
| Selected DDPM epoch 75, 50-step DDIM, EMA (run 4) | 4.1884 [3.9578, 4.4190] | 2.0758 [2.0574, 2.0942] |

Each model generated 10,000 images, compared with the same 10,000 official MNIST test images using torch-fidelity. Sampling is VAE prior decoding versus the DDPM-trained model's **50-step DDIM, eta 0, EMA** sampler. These are final measured values, not 64-image smoke results. The 95% intervals use a normal approximation from bootstrap standard errors (200 FID and 1,000 IS resamples). They describe resampling variability, not retraining uncertainty or ImageNet-to-MNIST domain mismatch. FID bootstrap means shifted upward; these point-centered approximate intervals are not bias-corrected and must not be presented as full population uncertainty.

Emma persisted the VAE evaluation to run **2** and the selected epoch-75 DDPM evaluation to run **4**. On December 16, 2026, her deployed Streamlit screenshots and copied output demonstrated **32 generated images per model**, labelled VAE run 2 and DDPM run 4, and the stored comparison table read through `/metrics`. The table showed the matching 10,000-image protocol and final scores above without the previous metadata warning. This establishes the app-reported served runs; it is not an independent download/hash check of server checkpoint files. [Original VAE evaluation record](docs/assets/evaluation_vae.json), [selected DDPM record](docs/assets/evaluation_ddpm.json), and [historical epoch-50 local timing record](docs/assets/timing_cpu_per_image_epoch50.json) preserve the protocol. Original local records have null run IDs; persistence bound each to its registered checkpoint, as recorded in [verification evidence](docs/VERIFICATION.md).

The **historical epoch-50** timing baseline on the same local CPU averaged **0.208 ms/image for VAE** and **246.095 ms/image for DDPM run 3**, including PNG encoding, after one warm-up and three trials of eight images. It excludes loading, signing, database, HTTP and browser time and is **not Render latency**. It shows VAE sampling was much faster for those exact checkpoints/settings. **Selected epoch-75 run 4 has no matched timing measurement yet**; the old timing must not be attached to it. Run 4 has lower FID than VAE; close IS values do not establish digit accuracy or overall superiority.

Emma supplied earlier hosted sampling, interpolation, reconstruction, animation-panel and trusted-key audit evidence. The December 16 screenshots additionally demonstrate the live 32-per-model Evaluation gallery and run-2/run-4 metric comparison. Measured cold-start recovery and full original-PNG comparison in the hosted audit remain unverified.

**CI:** run #4 for commit `4225ce5` succeeded, including the `tests`, `fidelity-fixture` and `reported-model-metrics` jobs (the run showed Node.js warnings). The last job recomputes the reported point FID/IS from cached model outputs; local cached-metric reproduction also passed for both models.

**Hosted evaluator: unmet requirement.** Both the original smoke attempt and the memory-reduced version on commit `14818ea` exceeded Render Free's 512 MB memory limit. Emma supplied 36 passing focused tests before deployment, but these do not prove live memory fit. She disabled `GENSTUDIO_ENABLE_EVALUATION`, and the redeployment returned Live with `/livez` responding 200. The hosted evaluator remains incomplete; the working gallery and stored metrics do not establish hosted FID/IS computation. See [evidence and limits](docs/VERIFICATION.md).

## Documents

- [Verification evidence and published curves/galleries](docs/VERIFICATION.md)
- [Convergence evidence](docs/CONVERGENCE_EVIDENCE.md)

- [Model card](MODEL_CARD.md)
- [Dataset card](docs/DATASET_CARD.md)
- [Theory](docs/THEORY.md) and [ethics](docs/ETHICS.md) (AI assistance disclosed)
- [Rubric checklist](docs/RUBRIC_CHECKLIST.md)
- [Deployment steps](docs/DEPLOYMENT.md)
- Evaluation methodology: [FID / Inception Score and sampling speed](#fid--inception-score-and-sampling-speed)
- [Data persisted / not persisted](#data-persisted--not-persisted)

## Architecture

```
Streamlit UI  --HTTPS-->  FastAPI (models, signing)  --service-role-->  Supabase
      \------------------ anon key, read-only audit queries -----------------^
```

The UI has no ML dependencies or privileged keys. The API is the only writer.

| Path | Contents |
|------|----------|
| `api/` | FastAPI service, MNIST models, training, provenance, evaluation |
| `shared/` | Request and response contracts |
| `ui/` | Streamlit app |
| `db/migrations/` | Supabase schema, applied by hand in order |
| `tests/` | Offline tests; live checks are opt-in |

The repository started from a course template (a VAE on synthetic shapes). Its
endpoints are still routed and are described under "Legacy template endpoints".

## Quickstart (local)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

pytest -q            # offline; live checks are opt-in and skip

cp .env.example .env                                   # API: Supabase URL, service key, signing, checkpoints
cp ui/.streamlit/secrets.toml.example ui/.streamlit/secrets.toml   # UI: API URL, Supabase URL, ANON key

uvicorn api.main:app --port 8000                       # terminal 1
cd ui && streamlit run app.py                          # terminal 2 (secrets are read from ui/)
```

The UI has seven tabs: Concepts, Sample from VAE, Sample from DDPM, Reconstruct,
Evaluation, Sample Audit, and Provenance & Model Card. Sample Audit reads Supabase
with the anon key and checks signatures only if `PROVENANCE_PUBLIC_KEY` is set to
a public key you trust. For the models see
[Serving the MNIST models](#serving-the-mnist-models-genstudio), including the
[migration order](#migration-order).

## MNIST data (GenStudio)

Code: [api/mnist_data.py](api/mnist_data.py). The synthetic-shape generator in
`shared/data.py` is unchanged. MNIST is never downloaded on import, API start-up
or in `pytest`; only an explicit `download=True` call (the command below) fetches it.

- **Splits:** official training set (60,000) → **55,000 train / 5,000 validation**,
  split deterministically with seed **42** (`split_train_val(..., seed=...)`,
  independent of global RNG state). The official **10,000-image test set** is kept
  separate for final evaluation only.
- **Tensors:** grayscale `float32`, shape `[batch, 1, 28, 28]`, values in `[0, 1]`.
  Any DDPM-specific scaling (e.g. to `[-1, 1]`) is left to the model code.
- **Loaders:** `make_loaders()` returns `train` (shuffled), `val`, `test`; batch
  size 128, `num_workers=0`, seeded shuffling.
- **Cache:** `data/` at the repo root (git-ignored, as are `artifacts/`,
  `checkpoints/` and `*.pt`/`*.pth`/`*.ckpt`/`*.safetensors`).
- Needs `torchvision==0.19.1` (in `api/requirements.txt`, not the UI's).

Download and inspect (about 11 MB, run from the repo root):

```bash
.venv/bin/python -m api.mnist_data
```

## MNIST VAE (local training)

Code: [api/mnist_vae.py](api/mnist_vae.py) (model, loss, sampling, checkpoint I/O),
[api/train_mnist_vae.py](api/train_mnist_vae.py) (training CLI),
[api/mnist_vae_artifacts.py](api/mnist_vae_artifacts.py) (galleries). None of it
touches FastAPI or Supabase; the legacy synthetic-shape VAE in `api/training.py`
is unchanged. Needs `matplotlib` (in `requirements-dev.txt`) for the ELBO curve.

- **Model:** MLP VAE, 784→512→256→(μ, logvar) with a mirrored decoder emitting
  Bernoulli **logits**. Default latent dimension **20** (`--latent-dim`); the latent
  space is not limited to 2-D. Interpolation (`MnistVAE.interpolate`) is a straight
  line between two full latent vectors (posterior means of two images, or two prior
  samples), decoded at each step.
- **Objective (minimised, nats per image):** `negative ELBO = recon + β·KL`, with
  `recon` = `binary_cross_entropy_with_logits` summed over 784 pixels, `KL` =
  KL(q(z|x) ‖ N(0, I)) summed over latent dims, averaged over examples, **β = 1**.
  `ELBO = −negative ELBO` (≤ 0, higher is better). Epoch means are sample-weighted,
  so a partial last batch counts correctly. MNIST is grayscale, so BCE uses soft
  targets and omits the continuous-Bernoulli normaliser: values are comparable
  within this project, not with binarised-MNIST papers.
- **Selection:** `best.pt` = lowest **validation** negative ELBO; early stopping
  (`--patience`, `--min-delta`) is recorded in `config.json`. The test set is not
  loaded during training; the artifact command uses it only to display reconstructions.
- **Checkpoints:** `state_dict` + architecture config (loaded with
  `weights_only=True`); no pickled models, nothing in Postgres.
- **Reproducibility:** the seed fixes init, sampling noise and shuffling, so reruns
  on the same device and torch build should match closely. This is **not**
  bitwise-guaranteed, and CPU vs Apple MPS (`--device mps|auto`) will differ numerically.
- **Outputs** (git-ignored `artifacts/mnist_vae/<run-name>/`): `best.pt`,
  `config.json`, `metrics.json`/`metrics.csv` (per-epoch train/val recon, KL,
  negative ELBO, ELBO, epoch seconds, total seconds), `elbo_curve.png`, and after
  the artifact step `samples.png`, `reconstructions.png`, `artifacts_manifest.json`.

All commands run from the repo root.

**1. Smoke test (CPU, ≤2 epochs, tiny subsets; proves the pipeline runs, nothing else):**

```bash
.venv/bin/python -m api.train_mnist_vae --run-name smoke --smoke --device cpu \
  --num-workers 0 --max-epochs 2 --train-subset 2000 --val-subset 500 --seed 42
.venv/bin/python -m api.mnist_vae_artifacts --run-dir artifacts/mnist_vae/smoke
```

Smoke outputs live in `artifacts/mnist_vae/smoke/`, contain `SMOKE_NOT_FINAL.txt`,
have `"smoke": true` in `config.json`, and carry a red *SMOKE TEST - NOT A TRAINED
MODEL* banner on every image. They are **not** the final model.

**2. Full training (all 55,000 / 5,000 images; CPU default, `--device mps` optional):**

```bash
.venv/bin/python -m api.train_mnist_vae --run-name full --device cpu \
  --seed 42 --batch-size 128 --lr 1e-3 --max-epochs 100 --patience 10 --latent-dim 20
```

**3. Artifact generation (reloads `full/best.pt`; 64 seeded prior samples + 32 test
original/reconstruction pairs from the posterior mean):**

```bash
.venv/bin/python -m api.mnist_vae_artifacts --run-dir artifacts/mnist_vae/full \
  --seed 0 --n-samples 64 --n-recon 32
```

## MNIST DDPM (local training)

Code: [api/mnist_ddpm.py](api/mnist_ddpm.py) (U-Net, schedule, loss, samplers, EMA,
checkpoints), [api/train_mnist_ddpm.py](api/train_mnist_ddpm.py) (training CLI),
[api/mnist_ddpm_artifacts.py](api/mnist_ddpm_artifacts.py) (galleries and denoising
trajectory). Pure torch; no FastAPI or Supabase. Reuses the seeded loaders in
`api/mnist_data.py` (images are rescaled from [0,1] to [-1,1] inside the DDPM code).

- **Model:** small eps-prediction U-Net, resolutions 28→14→7, channels 32/64/128
  (`--base-channels`), residual blocks with sinusoidal timestep embedding, and one
  self-attention layer at the 7×7 bottleneck (`--attention` / `--no-attention`). The exact
  parameter count is printed when training starts.
- **Schedule:** linear β from 1e-4 to 0.02, **T = 1000**; stored in every checkpoint's
  config. Timesteps are 0-indexed (`t = 0..T-1` uses `alpha_bar[t]`).
- **Objective:** `x_t = √ᾱ_t x_0 + √(1-ᾱ_t) ε`; loss = mean over pixels of `(ε − ε_θ(x_t, t))²`,
  averaged over examples, `t` uniform. (The "simple" loss of Ho et al.; the derivation from
  the ELBO belongs in the write-up.)
- **Weights:** training updates the raw U-Net and an EMA copy (`--ema-decay`, with
  warm-up). Each epoch reports validation loss for **both** raw and EMA weights on the
  same fixed (timestep, noise) draws, using a private generator (`--val-seed`) that
  never touches the global or training RNG. **`best.pt` is selected on EMA validation
  loss** (`--select-on raw` to change) and stores both weight sets; **sampling uses the
  EMA weights** by default. The test set is not loaded during training.
- **Checkpoints:** `best.pt` and a resumable `latest.pt` (optimizer, EMA state, epoch,
  history, early-stopping counters, RNG states), both `weights_only`-loadable `state_dict`s +
  config. An existing run directory is never overwritten: use `--resume` or a new `--run-name`.
  On `--resume`, the architecture/schedule come from the checkpoint.
- **Samplers** (one code path, `--sampler`):
  - `ddpm`: ancestral sampling over all T steps with posterior variance β̃_t.
  - `ddim --steps S --eta η`: a uniform subsequence of the *trained* timesteps
    (`round(linspace(T-1, 0, S))`). Each transition uses the trained ᾱ at the two visited
    timesteps, and the last one goes to ᾱ=1 (clean x_0). It does **not** reuse the adjacent-step
    DDPM formula across skipped steps. With all T steps and η=1 it reduces exactly to
    the DDPM posterior step (unit-tested, including the final step).
  - Predicted x_0 is clamped to [-1, 1] by default (`--no-clip-x0` to disable); ε is
    recomputed from the clamped x_0 so the update stays self-consistent.
  - Saved metadata records sampler name, steps, η, timestep list and selection rule,
    clipping, seed and weights. A reduced-step run with η=1 is labelled `ddim`, never `ddpm`.
  - **No claim is made that fewer-step samples match full-step quality; that must be
    measured** (inspect galleries side by side; FID/IS is a later task).
- **Outputs** (git-ignored `artifacts/mnist_ddpm/<run-name>/`): `best.pt`, `latest.pt`,
  `config.json`, `metrics.json`/`metrics.csv` (per-epoch train / val-raw / val-EMA loss, epoch
  seconds, total seconds), `loss_curve.png`; from the artifact step,
  `samples_<ckpt>-ep<N>_<sampler>_<steps>steps_eta<η>_seed<s>_<weights>.png` (≥32 seeded samples),
  `trajectory_<…>.png` (rows alternate x_t and predicted x_0 across timesteps) and
  `manifest_<…>.json`.
- **Reproducibility:** the seed fixes init, timestep/noise draws and shuffling, so
  same-device, same-torch-build reruns should match closely, but not bitwise. CPU and Apple
  MPS (`--device mps|auto`) differ numerically.
- **Stopping is configurable, and the loss alone does not prove convergence.** Early
  stopping (`--patience`, `--min-delta`, `--select-on`, `--max-epochs`) watches validation
  noise-prediction MSE, which flattens within the first few epochs and then barely moves while
  sample quality keeps changing. `--patience` therefore defaults to **0 (off)**, and a flat
  or non-improving loss is not evidence of good samples, nor does an early stop show the model is
  done. `--lr 2e-4` and `--max-epochs 100` are **provisional settings**, not evidence
  of convergence. During a long run, inspect intermediate galleries from the
  resumable checkpoint (on a different run directory copy, or briefly between epochs, since
  sampling competes for the same CPU/GPU):

  ```bash
  .venv/bin/python -m api.mnist_ddpm_artifacts --run-dir artifacts/mnist_ddpm/full \
    --checkpoint latest --sampler ddim --steps 50 --eta 0 --n-samples 32
  ```

  Compare galleries across checkpoints (digit-like strokes, diversity, no collapse or
  noise speckle), then decide whether to stop, extend with `--resume`, or change settings.
  Checkpoint selection never uses the official test set.
- **Recorded runtime:** the original 50 MPS epochs (run 3) took about 5,035 seconds (84 minutes); including the continuation to epoch 85, from which run 4 was selected, the cumulative record is about 10,707 seconds. This is local training time, not serving latency, and is not a device-controlled comparison with CPU VAE training.

All commands run from the repo root.

**1. Smoke test (CPU, ≤2 epochs, tiny subsets; proves the pipeline runs, nothing else):**

```bash
.venv/bin/python -m api.train_mnist_ddpm --run-name smoke --smoke --device cpu \
  --num-workers 0 --max-epochs 2 --train-subset 2000 --val-subset 500 --seed 42
.venv/bin/python -m api.mnist_ddpm_artifacts --run-dir artifacts/mnist_ddpm/smoke \
  --sampler ddim --steps 20 --eta 0 --n-samples 32
```

Smoke outputs live in `artifacts/mnist_ddpm/smoke/`, contain `SMOKE_NOT_FINAL.txt`, have
`"smoke": true` in `config.json`, and carry a red *SMOKE TEST - NOT A TRAINED MODEL* banner
on every image. They are **not** the final model.

**2. One-epoch benchmark (full data; use to choose CPU vs MPS and an epoch budget):**

```bash
.venv/bin/python -m api.train_mnist_ddpm --run-name bench_cpu --device cpu --max-epochs 1
.venv/bin/python -m api.train_mnist_ddpm --run-name bench_mps --device mps --max-epochs 1
```

**3. Full training (resumable; adjust `--max-epochs` after benchmarking):**

**Selected model:** a separate continuation copy resumed from epoch 50, reached epoch 85 and stopped with patience 10 / minimum improvement 0.0001. It selected epoch 75 (run 4), with cumulative recorded training time about 10,707 seconds. This supports a practical validation stopping criterion, not proof of a global optimum or an unchanged generated distribution. The run-4 switch is pushed and Render deployed it successfully, but the served checkpoint has not been checked. The command below is the original provisional plan, not the recorded continuation.

```bash
.venv/bin/python -m api.train_mnist_ddpm --run-name full --device cpu \
  --seed 42 --batch-size 128 --lr 2e-4 --max-epochs 100 --ema-decay 0.999
# continue an interrupted or extended run:
.venv/bin/python -m api.train_mnist_ddpm --run-name full --resume --max-epochs 150
```

**4. Artifact generation (reloads `full/best.pt`, EMA weights):**

```bash
.venv/bin/python -m api.mnist_ddpm_artifacts --run-dir artifacts/mnist_ddpm/full \
  --sampler ddpm --seed 0 --n-samples 64                     # all 1000 steps (slow on CPU)
.venv/bin/python -m api.mnist_ddpm_artifacts --run-dir artifacts/mnist_ddpm/full \
  --sampler ddim --steps 50 --eta 0 --seed 0 --n-samples 64  # reduced-step, same seed
```

## Provenance and audit logging (GenStudio)

Code: [api/provenance.py](api/provenance.py) (manifest, signing, verification),
[api/signing_keys.py](api/signing_keys.py), [api/thumbnails.py](api/thumbnails.py),
[api/sample_log.py](api/sample_log.py) and
[003_log_sample_rpc.sql](db/migrations/003_log_sample_rpc.sql). The sampling
endpoints (see [Serving the MNIST models](#serving-the-mnist-models-genstudio)) use these.

This is a **custom, C2PA-style manifest, not a C2PA implementation**: nothing is
embedded in the image, there is no certificate chain or trusted timestamp, and
C2PA tools cannot read it.

### What is signed

An Ed25519 signature covers every payload field: `sample_id`, `run_id`, model
family, checkpoint SHA-256, dataset id, seed, the full generation settings,
UTC `created_at`, the image hash and hashing convention, the thumbnail hash,
`key_id` and the algorithm.

- **Image hash:** lowercase hex SHA-256 of the exact PNG file bytes returned to the
  caller, taken before base64 encoding. Re-saving the same pixels changes it.
- **Diffusion settings:** sampler (`ddim` or `ddpm_ancestral`), steps, eta, the
  timestep-selection rule and the timestep list, clipping, raw/EMA weights, noise
  source, batch size and index, device and torch version.
- **Canonical bytes:** sorted-key, whitespace-free ASCII JSON, prefixed with
  `genstudio-provenance-v1\n`. Floats and nulls are rejected; `eta` and latent `z`
  are strings, so Postgres `jsonb` number formatting cannot change the signed bytes.

### What it does and does not prove

| A successful check shows | It does **not** show |
|---|---|
| Someone holding the private key for the trusted public key signed exactly this payload | That the claims are true. The API signs what it was told; a compromised server or leaked key can sign anything |
| The payload is unchanged since signing | That the named checkpoint really produced the image. Nothing re-runs the model |
| With the PNG supplied, these are the exact bytes the manifest describes | Anything about a screenshot, crop or re-encode. A hash mismatch does not mean "not AI-generated" |
| The stored columns and thumbnail agree with the signed payload | *When* it was signed: `created_at` is the server's own clock |
| | That no records are missing. The service-role key can delete rows, and deleting a run cascades to its samples |
| | Who requested the image, or that an image without a manifest is real |

**Why a trusted public key is required:** anyone can generate a key pair and sign a
false manifest that verifies against its own key. The verifier therefore takes the
public key from the caller and never from the envelope; `key_id` (the SHA-256 of
the public key) only says which trusted key to use. Get that key from somewhere
other than the database that holds the manifests.

The database does not verify signatures. Migration 003 only checks that the row
agrees with the payload, so readers must verify:

```python
audit = get_sample_audit(sample_id)
verify_sample_audit(audit, load_public_key("keys/provenance_ed25519_public.pem"), png_bytes)
```

### Data persisted / not persisted

Persisted: hashes, seed, settings (including any caller-supplied latent `z`), the
signed manifest, and a preview of at most 14x14 pixels whose base64 text is at most
4096 bytes. Not persisted: full PNG files, private keys, uploaded reconstruction
inputs (only their SHA-256). A 28x28 MNIST output is therefore stored downsampled; the digit is often
still recognisable, so this is not anonymisation. The manifest signs the hash of
the full returned PNG and the hash of the preview separately, and only the full PNG
passes image verification. The 14x14 limit is enforced by the Python code; the
database checks only the base64 size. Both audit tables are **publicly readable**.
Log generated samples only, never reconstructions of uploads.

### Signing keys

Generate once, by hand. The command refuses to overwrite and prints only paths and
the public `key_id`:

```bash
.venv/bin/python -m api.signing_keys generate
```

Then add to `.env`: `PROVENANCE_PRIVATE_KEY_FILE=keys/provenance_ed25519_private.pem`.
`keys/` and `*.pem` are git-ignored. To publish the public key, paste its PEM text
into the project documentation.

**On Render (later):** in the service's Environment settings, either add a secret
`PROVENANCE_PRIVATE_KEY` containing the whole PEM, or add the PEM as a Secret File
and set `PROVENANCE_PRIVATE_KEY_FILE=/etc/secrets/<filename>`. Set exactly one.
The API never generates or rotates keys; without one, signing raises an error and
nothing unsigned is produced. To rotate, move the old files aside, generate again,
and keep every old **public** key so earlier manifests can still be verified.

### Logging and retries

`prepare_sample(...)` signs a record; `log_sample(record)` inserts the sample and
manifest in one transaction. If it raises, treat the generation as failed. Retry
with the **same record**: an identical retry succeeds, different content under the
same `sample_id` is rejected, and the original is never overwritten. `run_id` must
be a `runs` row whose `model_family` matches the manifest.

### Migration order and manual verification

1. Apply the migrations in the [migration order](#migration-order). This check
   needs 001-004.
2. Add `SUPABASE_ANON_KEY` to `.env` next to the URL and service-role key.
3. Run the opt-in check, **that file only**. It writes one temporary run and a few
   samples signed with a throwaway key, then deletes them:

   ```bash
   GENSTUDIO_LIVE_AUDIT_CHECK=1 .venv/bin/python -m pytest tests/test_live_audit.py -v
   ```

   It covers logging, retrieval by `sample_id`, signature and image-hash
   verification, retries, denied anonymous writes and RPC execution, and rollback.
4. Confirm in the Table Editor that no row with
   `hyperparameters.purpose = "temporary live audit check"` remains in `runs`.

### Verification results

| Check | What it exercises | Result |
|---|---|---|
| Live audit check (`tests/test_live_audit.py`), run by Emma on the project Supabase database, recorded 2026-12-12 | Real Supabase REST API and Postgres | **4 passed, 1 warning** |
| Offline suite (plain `pytest`), run 2026-12-13 | Python code with a mocked database; **not** the SQL; Claude-reported integrated result | 251 passed, 7 skipped |
| GitHub CI run #4, commit `4225ce5` (user-confirmed) | Offline tests, synthetic torch-fidelity fixture, cached model-metric reproduction; opt-in live database checks are not part of CI | All jobs succeeded |

The live check passed only after the `runs` grants now in
`004_runs_service_role_grants.sql` were applied by hand. It has not been run
against a fresh project built from the four migration files.

**Testing the SQL on a local Postgres:** the migrations need Supabase's roles
prepared first. 001 and 002 create policies `to anon`, so they fail if that role
does not exist. Before applying them, create `anon`, `authenticated` and
`service_role` (the last with `bypassrls`), and grant all three usage on the
`public` schema. To test the revocations meaningfully, also copy Supabase's default
privileges, which grant new tables and functions to those roles.

## Serving the MNIST models (GenStudio)

Code: [api/genstudio.py](api/genstudio.py) (endpoints),
[api/model_registry.py](api/model_registry.py) (loading),
[api/sampling.py](api/sampling.py) (generation and preprocessing),
[api/register_models.py](api/register_models.py) (registration).

### Migration order

Run in the Supabase SQL Editor, each once, in this order (all are safe to re-run):

| # | File | Adds |
|---|---|---|
| 1 | `db/migrations/001_init.sql` | Template tables |
| 2 | `db/migrations/002_genstudio.sql` | GenStudio run columns, `samples`, `provenance_manifests` |
| 3 | `db/migrations/003_log_sample_rpc.sql` | Atomic sample + manifest insert |
| 4 | `db/migrations/004_runs_service_role_grants.sql` | Backend privileges on `runs` |
| 5 | `db/migrations/005_reconstruction_inputs.sql` | Upload-hash table; one run per checkpoint |
| 6 | `db/migrations/006_evaluations.sql` | Evaluation history and validated metric promotion |
| 7 | `db/migrations/007_runs_anon_read.sql` | Explicit anon run SELECT for Sample Audit |

Apply 005 before registering. It fails, changing nothing, if two runs already hold
the same checkpoint.

### Registration

In `.env` set `SUPABASE_URL`, `SUPABASE_SERVICE_KEY` and one of
`PROVENANCE_PRIVATE_KEY_FILE` / `PROVENANCE_PRIVATE_KEY`
([Signing keys](#signing-keys)). Then preview the rows (no database) and register:

```bash
.venv/bin/python -m api.register_models vae ddpm --dry-run
.venv/bin/python -m api.register_models vae ddpm
```

It prints the four `GENSTUDIO_*` lines to add to `.env`. Other checkpoint
locations: `--vae-checkpoint PATH`, `--ddpm-checkpoint PATH`.

Registration reads each `best.pt` with the `config.json` and `metrics.json` beside
it, and records the config (without local paths, since `runs` is publicly
readable), training seconds, dataset identity and checkpoint SHA-256. FID and IS
stay null. Running it again reuses the existing run. The dataset identity comes
from the training configuration; the checkpoint itself does not prove it.

Before serving, the API checks the run's family, dataset and checkpoint hash
against the file. Models load on CPU on first use and stay cached; restart after
replacing a file.

### Local startup

From the repository root:

```bash
.venv/bin/uvicorn api.main:app --port 8000
curl localhost:8000/healthz   # liveness; loads no model
curl localhost:8000/readyz    # loads both models; 503 names what is wrong
```

Interactive API documentation is at `http://localhost:8000/docs`.

### Endpoints

| Method | Path | Notes |
|---|---|---|
| `POST` | `/sample_vae` | `batch_size`, `seed`; or `latents`; or `interpolate: {z_start, z_end, steps}` |
| `POST` | `/sample_ddpm` | `batch_size`, `seed`, `sampler` (`ddim`, default 50 steps, eta 0; or `ddpm`, all 1000), `steps`, `eta`, `clip_x0`, `weights` (default `ema`) |
| `POST` | `/reconstruct_vae?invert=false` | Raw PNG/JPEG body |
| `GET` | `/samples?limit=&offset=` | Newest first, with run, manifest summary and thumbnail |
| `GET` | `/provenance/{sample_id}` | Signed envelope; 404 if unknown |
| `GET` | `/public-key` | Current public key and `key_id` |
| `GET` | `/metrics` | Read-only: stored values, evaluation conditions and history, dataset card, comparability; FID/IS say `not evaluated` until persisted |
| `POST` | `/evaluations`, `/evaluations/{job_id}/persist` | Operator only, disabled by default (see FID / IS below) |
| `GET` | `/readyz` | 200 only if the GenStudio tables are readable and the signing key and both models work; the server log names a failing table and error code. Write privileges are not checked |

**Denoising animation.** `POST /sample_ddpm` with `"trajectory_frames": 2..20`
(and `batch_size` 1) also returns that many evenly spaced states of the same run,
plus the final one, which is byte-identical to the signed image. Intermediate
frames are **not** signed or stored.

### Examples

```bash
# VAE: prior samples; then the same model on supplied latents (20 values each)
curl -X POST localhost:8000/sample_vae -H 'content-type: application/json' \
  -d '{"batch_size": 8, "seed": 0}'
ZERO='[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]'
ONE='[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]'
curl -X POST localhost:8000/sample_vae -H 'content-type: application/json' \
  -d "{\"interpolate\": {\"z_start\": $ZERO, \"z_end\": $ONE, \"steps\": 8}}"

# DDIM (default, 50 steps) and full 1000-step DDPM
curl -X POST localhost:8000/sample_ddpm -H 'content-type: application/json' \
  -d '{"batch_size": 32, "seed": 0}'
curl -X POST localhost:8000/sample_ddpm -H 'content-type: application/json' \
  -d '{"batch_size": 2, "seed": 0, "sampler": "ddpm"}'

# Reconstruction (raw bytes, not a form)
curl -X POST localhost:8000/reconstruct_vae -H 'content-type: image/png' \
  --data-binary @digit.png

# Audit reads
curl 'localhost:8000/samples?limit=10&offset=0'
curl localhost:8000/provenance/<sample_id>
curl localhost:8000/public-key
curl localhost:8000/metrics
```

A sampling response (base64 shortened):

```json
{"model_family": "ddpm", "run_id": 1, "checkpoint_sha256": "...", "key_id": "ed25519:...",
 "settings": {"sampler": "ddim", "steps": 50, "eta": 0.0, "weights": "ema", "clip_x0": true,
              "seed_rule": "image i uses seed + i"},
 "samples": [{"sample_id": "...", "index": 0, "seed": 0, "image_png": "iVBOR...",
              "sha256": "...", "provenance_url": "/provenance/...", "z": null}]}
```

### Errors

Errors are `{"detail": {"code": ..., "message": ...}}`, without credentials, URLs,
paths or stack traces. Request validation errors are instead FastAPI's
`{"detail": [{"type", "loc", "msg"}]}`.

| Status | `code` | Meaning and what to do |
|---|---|---|
| 403 | `legacy_writes_disabled` | Template `/datasets` or `/train` is off ([see below](#legacy-template-endpoints)) |
| 404 | `sample_not_found` | No such `sample_id` |
| 413 | `upload_too_large` | Upload over 1 MiB |
| 415 | `unsupported_media_type` | Send `image/png` or `image/jpeg` |
| 422 | (validation list) | Field missing, unknown or out of range |
| 422 | `batch_too_large`, `step_budget_exceeded` | Ask for less per request |
| 422 | `invalid_sampler_settings`, `wrong_latent_dim` | Fix the setting named in the message |
| 422 | `invalid_image` | Unreadable, animated or wrongly sized image |
| 429 | `busy` | Another generation is running; honour `Retry-After` |
| 500 | `signing_failed`, `audit_integrity_error` | Server-side fault; check the logs |
| 503 | `model_not_configured`, `checkpoint_unavailable` | Check the `GENSTUDIO_*` values and files |
| 503 | `model_verification_failed` | Run row and checkpoint disagree; register the right file |
| 503 | `signing_unavailable` | Set exactly one signing-key variable |
| 503 | `database_unavailable` | Supabase unreachable or refusing; retry |
| 503 | `audit_logging_failed` | See **Failures** below before retrying |

**Seeds.** Image `i` of a request uses seed `seed + i` and is computed on its own.
The manifest records that seed with `batch_size=1`, so requesting the same settings
with `batch_size=1` and that seed gives the same PNG bytes on the same machine,
torch build and thread count. This is not promised across machines. Seeds are
32-bit. A supplied latent has no seed (recorded as 0); the signed `z` reproduces it.

**Limits.** At most 64 images per request; DDPM `batch_size x steps` at most 4000
(so four full 1000-step images); one generation at a time per process, otherwise
429 with `Retry-After`. All configurable (`.env.example`). Run one server worker,
or the limit applies per worker.

**Failures.** Images are returned only after every sample and manifest is logged.
A batch is **not** atomic: each sample is its own transaction. On
`audit_logging_failed`, `committed_sample_ids` stay stored (their images were not
returned, but their settings reproduce them), `unconfirmed_sample_id` may or may
not be stored, and a retry of the request creates new ids.

**Uploads and reconstructions.** Up to 1 MiB and 8-1024 pixels per side. MNIST's
convention is assumed: a light digit on a dark background (`invert=true`
otherwise). EXIF orientation, transparency onto the background, grayscale,
optional inversion, black padding to a square, bilinear resize to 28x28; no
cropping or digit centring. The posterior mean is decoded. The only thing stored
is the SHA-256 of the uploaded bytes (not publicly readable). The reconstruction is
derived from the upload, so it is returned and **not** stored, thumbnailed, signed
or listed. The legacy `image_metadata` table is not used for uploads.

**Keys.** `/public-key` tells you what the server says its key is, which is not the
same as trusting it. Compare `key_id` with a copy obtained elsewhere. Only the
current key is served.

### Legacy template endpoints

`/runs` and `/runs/{id}` return both row kinds, with extra fields and nulls where a kind has no value. `/livez` is the process-only host health check; `/healthz` reports dependency status; `/readyz` checks database, signer and both models.

`POST /datasets` and `POST /train` are unauthenticated writes, so they are
**disabled by default** (403), as are `/generate`, `/reconstruct`, `/interpolate` and
`/latent_scatter`. To use the template's Train tab **locally**:

```bash
GENSTUDIO_ENABLE_LEGACY_WRITES=true .venv/bin/uvicorn api.main:app --port 8000
```

Only `true` or `1` enables them. Never set it on a public deployment;
`render.yaml` does not. The switch also guards the legacy model-use routes listed above. GenStudio sampling and reconstruction remain public and write audit rows; per-request work and concurrency bounds are not user authentication or rate limiting.

### Tests

```bash
.venv/bin/python -m pytest -q     # tiny models, fake database, external network blocked
```

The **end-to-end check** is opt-in; run by hand, it passed (four signed samples verified). It uses the real
checkpoints, registered runs, your signing key and real Supabase, and checks both
samplers, the `/samples` joins, provenance retrieval, signatures and image and
thumbnail hashes, trusting `keys/provenance_ed25519_public.pem` (or
`GENSTUDIO_TRUSTED_PUBLIC_KEY_FILE`) rather than what the server reports. It
leaves **4 samples and manifests** in the project. It does not cover
reconstruction, full 1000-step DDPM or a deployed server. After migrations and
registration:

```bash
GENSTUDIO_LIVE_E2E=1 .venv/bin/python -m pytest tests/test_live_e2e.py -v -s
```

The template round-trip test also writes to Supabase and now needs
`GENSTUDIO_LIVE_ROUNDTRIP=1`.

**Not done yet.** A completed hosted evaluation on the Render free tier (see
[Persistence and the API](#persistence-and-the-api)), a check of which DDPM
checkpoint the deployed service returns, and hosted speed measurements.

## FID / Inception Score and sampling speed

Full 10,000-image results for VAE run 2 and DDPM run 4 are complete and persisted
([recorded results](#recorded-results-and-verification)).

### Protocol

| Item | Value |
|------|-------|
| Library | `torch-fidelity==0.4.0`, `inception-v3-compat`, weights SHA-256 `6726825d0af5…` (pinned) |
| Reference | all 10,000 official MNIST test images (smaller runs: a seeded subset, seed 2026) |
| Generated | 10,000 per model; image `i` uses seed `1,000,000 + i`, the API's per-image rule, computed in batches |
| VAE | decoder on N(0, I) prior draws |
| DDPM | **DDPM-trained, DDIM sampling**: 50 steps, eta=0, clipped x0, EMA weights (not 1000-step ancestral DDPM) |
| Preprocessing | [0,1] floats, rounded to uint8, gray repeated to RGB; torch-fidelity then resizes (TF1-style bilinear, 299x299) and applies `(x-128)/128`. Nothing is resized or normalised beforehand |
| IS | 10 splits; the split standard deviation is **not** a confidence interval |

Each run writes `artifacts/evaluations/<time>/result_<family>.json`: checkpoint
SHA-256, versions, platform, devices, batch sizes, sampler, seeds, reference
indices hash (the list is in `reference_indices.json`), pixel hashes and the git
commit. Exact pixel and metric repeats are expected only on the same machine,
devices, versions and batch sizes (CPU and MPS smoke FIDs differed by under 0.001).

### Intervals

95% intervals are `point +/- 1.96 x` the bootstrap standard deviation, from cached
features (Inception is not rerun). IS resamples the generated logits; FID
resamples reference and generated features independently. Percentiles and the
bootstrap mean are stored too, because resampling with replacement shifts both
metrics. The interval does not correct finite-sample bias and says nothing about
retraining variability. A FID replicate costs about 3 s at 10,000 images using a
symmetric form of the same trace (about 1e-6 relative agreement with
torch-fidelity, checked before use); torch-fidelity's own routine took 8-27 s.
FID intervals are marked **unavailable, with the reason**, if not requested or if
there are at most 2048 images per set.

### What these metrics can and cannot say (MNIST)

- **FID** compares Gaussian summaries of ImageNet InceptionV3 features. 28x28
  gray digits upsampled to 299x299 are far from that network's training data, so
  it may weigh stroke texture and blur over digit identity. It depends on sample
  count and can look good for a model that copies training images.
- **IS** rewards confident and varied *ImageNet* class predictions. It is **not
  digit-class accuracy**, ignores the reference set, and can miss mode dropping
  within a digit. The official 10,000-image MNIST reference scored 2.1284 in this protocol; this is an ImageNet classifier result, not digit recognition accuracy.
- Neither detects memorisation. Read both beside the sample galleries.

### Sampling speed

Timing covers generation (including transfer to CPU) and PNG encoding, reported
separately; model loading, signing, database and network are excluded. After
warm-up, repeated trials give mean, standard deviation, median, min and max batch
latency, ms/image and images/s. `batch` mode measures throughput; `per_image`
mode mirrors the API's one-seed-at-a-time path. Compare models only on the same
device and mode.

Smoke timing on an Apple M2 (3 trials, DDIM 50; indicative only), generation ms/image:

| Device, mode, images | VAE | DDPM |
|---|---|---|
| CPU, batch, 16 | 0.02 | 473 |
| CPU, per_image, 8 | 0.07 | 246 |
| MPS, batch, 16 | 0.10 | 74 |

### Commands

```bash
.venv/bin/python -m api.mnist_data                     # once, if MNIST is not cached
.venv/bin/python -m api.evaluate download-weights      # once, about 92 MB

# smoke: proves the pipeline only
.venv/bin/python -m api.evaluate smoke vae ddpm
.venv/bin/python -m api.evaluate cross-check vae ddpm  # equals torch_fidelity.calculate_metrics

# full (canonical) evaluation
OPENBLAS_NUM_THREADS=4 .venv/bin/python -m api.evaluate run vae ddpm \
    --device mps --generation-device mps --bootstrap 1000 --fid-bootstrap 200 --max-seconds 10800

# timing: run on an otherwise idle machine
for d in cpu mps; do
  .venv/bin/python -m api.evaluate timing vae ddpm --device $d --mode batch --images 64 --repeats 10
done
.venv/bin/python -m api.evaluate timing vae ddpm --device cpu --mode per_image --images 16 --repeats 5

# persistence (needs migration 006): preview, then write
.venv/bin/python -m api.evaluate persist <result_vae.json> --timing <timing.json>
.venv/bin/python -m api.evaluate persist <result_vae.json> --timing <timing.json> --yes
```

`--n` below 10,000 runs faster, but FID is then biased upwards, intervals widen
and the result is non-canonical: stored in history only, never in `runs.fid`.

### Persistence and the API

Migration `006_evaluations.sql` (applied by Emma to Supabase on December 13, 2026) adds the
`run_evaluations` history table. Its function is the only write path: it rejects a
missing or non-false smoke flag and missing, non-numeric, non-finite or
inconsistent metric fields. It also revokes `UPDATE` on `runs` from the API roles.
Claude reported 45 checks in a disposable local Postgres with Supabase-like roles and default grants. Emma subsequently supplied successful live persistence output for both evaluations. This verifies the used write/read paths, not a complete privilege audit.

**Reduced-count evaluations never populate the canonical `runs` metrics**: under
the current rule both the generated and reference sets must have 10,000 images.

Persisted: metrics, intervals, protocol, environment and
optional timing. Not persisted: generated images, features, reference index list
(only its hash), Inception weights. Only the canonical protocol fills the run's
FID/IS columns; earlier evaluations remain in history.

`POST /evaluations` needs `GENSTUDIO_ENABLE_EVALUATION=true` and a bearer
`GENSTUDIO_EVAL_TOKEN` of 32+ characters; storing also needs
`GENSTUDIO_ENABLE_EVALUATION_PERSIST=true`. One job runs at a time, holds the
generation slot (sampling returns 429), stops at `GENSTUDIO_EVAL_TIMEOUT_SECONDS`
(default 3 h, checked between batches) and lives in one process's memory, so **a
restart loses it**. It needs the weights and MNIST already on disk. Full
evaluations were run locally with the CLI.

**Hosted result: two memory failures.** The original 32-image-per-model smoke attempt exceeded 512 MB. The memory-reduced version loads only the test split, generates images before loading Inception and releases Inception before metric calculation. Emma ran the focused evaluation/data tests (36 passed, 3 warnings), pushed commit `14818ea` and used `scripts/hosted_smoke.py` against that deployed commit. It reached DDPM feature extraction before Render reported another memory failure at 2:55 PM MST on December 16. No completed hosted result was obtained. Emma then disabled `GENSTUDIO_ENABLE_EVALUATION` and supplied a successful deployment with healthy `/livez` responses. Sampling and stored metric display work; hosted metric computation remains unmet. CI #4 covers the earlier commit `4225ce5`; no CI result for `14818ea` has been supplied. A paid plan is outside this project's budget.

### CI

`.github/workflows/ci.yml` runs the offline tests, plus **real** torch-fidelity on
a fixed synthetic fixture (`tests/test_live_fidelity.py`). The synthetic fixture job alone does **not** reproduce reported model metrics. A separate `reported-model-metrics` job recomputes the reported VAE and DDPM point FID/IS from committed cached evidence ([method and limits](docs/CI_REPRODUCTION.md)). All three jobs succeeded in CI run #4 for commit `4225ce5`; changes made after that commit need a new run.

## Engineering report

Prepared with AI assistance from the project evidence documented in [AI-use documentation](docs/AI_USE_DOCUMENTATION.md). Technical results and limitations are distinguished from personal experience.

### Engineering analysis and justification

GenStudio compares two unconditional generative models on MNIST: a variational autoencoder (VAE) and a denoising diffusion probabilistic model (DDPM). MNIST's small grayscale images make a trained demonstration more manageable than face generation while allowing visible differences in reconstruction, generation and sampling cost. The official training set was divided deterministically into 55,000 training and 5,000 validation images. The 10,000 official test images were excluded from training and checkpoint selection and used as the reference for final generative evaluation. Labels were not used to train either model, so the interface cannot request a particular digit.

The VAE is an MLP with 784 input pixels, hidden sizes 512 and 256, and a 20-dimensional Gaussian latent representation. Its encoder predicts a mean and log variance. Reparameterization samples a latent while retaining a differentiable path to the encoder. Training minimizes reconstruction binary cross-entropy plus the KL divergence to a standard normal prior, with beta equal to one. The reconstruction term rewards retaining image information; KL regularization supports generation from prior draws rather than only decoding encoded inputs. Because MNIST has grayscale values, BCE uses soft targets. The resulting objective omits the continuous-Bernoulli normalization and should not be compared directly with binarized-MNIST likelihoods in papers.

The DDPM uses a 1,840,449-parameter U-Net with timestep conditioning, a bottleneck attention layer and a 1,000-step linear noise schedule. During training, a random timestep determines how much known Gaussian noise is added to an image; the network predicts that noise using MSE. The Concepts tab connects this objective to a reweighted variational bound. The displayed and evaluated reduced-step output uses the trained DDPM with 50-step DDIM sampling, eta zero, clipped clean-image predictions and exponential-moving-average weights. This is a different inference procedure from 1,000-step ancestral DDPM, not a claim that adjacent DDPM updates can simply skip timesteps.

The VAE ran for 100 CPU epochs, about 664 seconds, selecting epoch 90 by validation negative ELBO. Its selected negative ELBO was 98.7943 nats per image, including reconstruction 78.2868 and KL 20.5075. The DDPM continuation stopped at epoch 85 after ten epochs without improvement exceeding 0.0001, selecting epoch 75 at EMA validation MSE 0.0212010. Its cumulative training record is about 10,707 seconds. The final EMA loss was slightly lower, but below the minimum-improvement threshold. Both runs support practical plateau/stopping criteria without proving global or distributional convergence. Finite losses and usable samples support stability in these runs; different objectives, devices and one seed limit generalization.

In the shared galleries, both models produced mostly recognizable digits. VAE samples were generally softer and some were ambiguous. Its held-out reconstructions usually preserved digit identity while smoothing strokes. DDPM samples appeared crisper but included malformed or ambiguous strokes. These are qualitative observations from particular galleries, not proof of coverage or freedom from memorization. The report presents them alongside metrics because a single number cannot convey whether a generated mark resembles a useful handwritten digit.

Final evaluation used torch-fidelity with 10,000 generated images per model and the same 10,000 test references. VAE FID was 21.2520; selected epoch-75 DDPM/DDIM FID was 4.1884, favoring the diffusion model under this protocol. IS was 2.1072 for VAE and 2.0758 for DDPM; the reference IS was 2.1284. Their close IS values do not contradict the visual/FID difference. IS measures confidence and diversity of ImageNet predictions, does not use the real reference distribution and is not digit-class accuracy. FID also uses ImageNet features, making both metrics imperfect proxies for small handwritten digits. Neither establishes truthfulness, originality or absence of memorization.

The recorded intervals use bootstrap standard errors: 200 FID and 1,000 IS resamples. FID intervals are approximately [20.6870,21.8170] and [3.9578,4.4190]; IS intervals are [2.0866,2.1277] and [2.0574,2.0942]. They are normal approximations centered on the observed statistic, not bias-corrected intervals. FID bootstrap means shifted upward, so these intervals should not be interpreted as complete uncertainty about a population distance. They omit retraining and domain uncertainty.

A historical matched CPU timing used one warm-up and three trials of eight images. Generation plus PNG encoding averaged 0.2078 milliseconds per VAE image and 246.0952 milliseconds for epoch-50 DDPM run three, favoring the single-pass VAE. This is not a speed measurement of selected epoch-75 run four. Signing, database, HTTP, loading and browser time were excluded; these are not Render measurements. The deployed gallery now reports VAE run two and DDPM run four, with 32 samples each and the matching stored metric table. Two hosted evaluator smoke attempts exceeded 512 MB, including the memory-reduced version; hosted evaluation is disabled and remains incomplete.

### Ethical reflection and worldview

A realistic scaled harm is forged handwritten figures presented as a person's genuine writing: a generated digit could alter a payment amount, delivery quantity or grade on a scanned record. This demonstration is limited to unconditional 28-by-28 digits and does not imitate a named writer, so ordinary editing could be easier. Nevertheless, the service pattern could be reused with higher-resolution, conditional generators, increasing the plausibility of fraud and the difficulty of resolving disputes. The person wrongly charged or accused may never have used the service.

GenStudio attaches a custom C2PA-style provenance manifest to each served generated sample. An Ed25519 signature covers the sample and run identifiers, checkpoint hash, dataset, seed, generation settings and image hash. The image hash covers the exact PNG bytes returned before base64 encoding. Supabase saves each sample and manifest atomically so an insertion failure cannot leave that sample without its receipt. Audit rows expose only a bounded preview, hash and parameters rather than full image files. Upload reconstruction logging records only the input hash.

A downstream consumer needs the original PNG and a public key obtained through a trusted channel. A valid signature shows that the corresponding private-key holder signed the unchanged payload; matching the PNG hash binds that payload to those exact bytes. It does not independently prove the model ran, the timestamp is accurate or every claim is true. A compromised server or stolen key could sign false assertions. The audit view therefore distinguishes verifying the signature and stored row from actually comparing an uploaded original PNG. Database operators may delete records, and absence of a record does not establish human origin.

This implementation is not standards-compliant C2PA: it has no interoperable embedded manifest, certificate chain or trusted timestamp. Standards-based content credentials could help downstream tools discover and validate provenance more consistently, but would still communicate signed assertions rather than factual truth. A screenshot, crop or re-encoding changes the exact-byte binding. Consumers should neither treat a failed hash match as proof of deception nor an unsigned file as proof that a human created it.

Watermarking would provide a complementary signal when file metadata is stripped. An invisible watermark might survive some transformations, while a visible synthetic label could inform an honest viewer immediately. Neither is implemented here. Small grayscale images provide little capacity, transformations and deliberate removal can damage a watermark, and false positives or negatives would matter to people accused of forgery. A visible label is easy to crop. Provenance and watermarking can reduce uncertainty for cooperative users but cannot compel dishonest users to retain evidence.

Governance should accompany technical safeguards: name an accountable owner, state acceptable use, review new capabilities before release, protect and rotate signing keys, and provide a reporting and correction process. More capable models would warrant stronger access controls and quotas. Retention rules should cover publicly readable previews and parameters, because even a 14-by-14 digit preview is recognizable and hashing is not anonymization. These measures are proposals unless separately implemented; concurrency limits alone are not authentication or per-user rate limiting.

The assignment's Ephesians 4:25 ESV instruction—“Therefore, having put away falsehood, let each one of you speak the truth with his neighbor”—supports a duty to describe the system and its safeguards honestly. A stranger can check signed provenance against a trusted key and exact file, but cannot verify truth from a signature. Stewardship includes resisting false assurance and acknowledging incomplete checks. Applied to GenStudio, this means publishing measured limitations, distinguishing signed claims from established facts, and preserving evidence even when it reveals an incomplete requirement. The obligation to a neighbor includes avoiding both deceptive synthetic content and exaggerated promises about safeguards.

## Legacy template API endpoints

The synthetic-shape template endpoints (MNIST ones are listed above):


| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/datasets` | Register a synthetic image dataset (params only) |
| `POST` | `/train` | Train the VAE, persist a run + artifact, return metrics |
| `GET`  | `/runs/{run_id}` | Fetch one run |
| `GET`  | `/runs` | List recent runs |
| `POST` | `/generate` | Decode a chosen latent point (or a prior sample) |
| `POST` | `/reconstruct` | Encode a synthetic sample, decode it, log the hash |
| `POST` | `/interpolate` | Decode a straight-line latent walk between two images |
| `POST` | `/latent_scatter` | Encode a labelled batch to 2-D latent coordinates |
| `GET`  | `/classes` | The class labels used to colour the latent scatter |
| `GET`  | `/healthz` | Liveness / DB ping |
| `GET`  | `/version` | Build SHA + torch version |
