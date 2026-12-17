# Model Card: GenStudio MNIST VAE and DDPM

GenStudio serves two unconditional generators of 28x28 grayscale handwritten
digits and records a signed provenance manifest for each served sample. Data:
[dataset card](docs/DATASET_CARD.md). Harms and governance:
[ethics discussion](docs/ETHICS.md). Protocols and commands:
[README](README.md).

Both are trained from scratch in PyTorch 2.4.1 on the same 55,000/5,000
train/validation split (seed 42). Neither sees digit labels, so you cannot ask
either model for a particular digit.

## Models

| | VAE | DDPM |
|---|---|---|
| Code | [api/mnist_vae.py](api/mnist_vae.py) | [api/mnist_ddpm.py](api/mnist_ddpm.py) |
| Architecture | MLP 784-512-256 to (mu, logvar), mirrored decoder with Bernoulli logits | U-Net predicting noise; 28/14/7 resolutions, channels 32/64/128, self-attention at 7x7 |
| Latent | 20 dimensions, prior N(0, I) | No compressed latent; noise x_T is image-shaped |
| Parameters | 1,082,680 (computed from layer sizes) | 1,840,449 |
| Objective | Negative ELBO: summed pixel BCE + KL, beta = 1 | Noise-prediction MSE, uniform t; T = 1000, linear beta 1e-4 to 0.02 |
| Optimiser | Adam, lr 1e-3, batch 128 | Adam, lr 2e-4, batch 128, gradient clip 1.0, EMA 0.999 (with warm-up) |
| Run | CPU, 100 epochs, about 664 s | Apple MPS continuation from epoch 50, stopped at 85; cumulative about 10,707 s |
| Selected checkpoint | Epoch 90, lowest validation negative ELBO | Epoch 75 under patience 10 / min_delta 0.0001 on EMA validation loss; registered run 4 |
| Sampling | Decode prior draws, supplied latents, or a line between two latents | DDIM, 50 steps, eta 0 by default; 1000-step ancestral DDPM on request; EMA weights and clipped x0 by default |

## Training results (validation, not test)

| Model | Quantity | Value |
|---|---|---|
| VAE, epoch 90 | Negative ELBO (nats/image) | 98.79 |
| | Reconstruction BCE | 78.29 |
| | KL | 20.51 |
| Selected DDPM, epoch 75 | Noise MSE, EMA weights | 0.0212010 |
| | Noise MSE, raw weights | 0.0217739 |

Sources: local `artifacts/mnist_vae/full/metrics.json` and `artifacts/mnist_ddpm/convergence_check/metrics.json`, plus their configuration and epoch-75 artifact manifest. [VAE ELBO curve](docs/assets/vae_elbo_curve.png) and [DDPM loss curve](docs/assets/ddpm_loss_curve.png) are included for a fresh clone. The two objectives are different
quantities and **cannot be compared with each other**. The VAE values use soft
grayscale targets, so they are not comparable with binarised-MNIST results.

**Practical stopping evidence.** VAE selected epoch 90 and stopped at epoch 100. The separate DDPM continuation selected epoch 75 at EMA validation loss 0.0212010, then stopped at epoch 85 after ten epochs without an improvement greater than 0.0001. Epoch-85 loss 0.0211051 was slightly lower but did not clear that threshold. These are practical stopping criteria, not proof of a global optimum or of an unchanged generated distribution. See [convergence evidence](docs/CONVERGENCE_EVIDENCE.md).

**Deployment status:** run 4 / checkpoint SHA-256 `1b3950ce9a0a36b9fd50ccb7c4881762687ff15eaf95eb0b856f4a837d27e50d` is the selected and persisted DDPM. Emma's December 16 deployed UI evidence shows 32 VAE run-2 and 32 DDPM run-4 samples plus their matching stored metrics. This verifies the app-reported run identities, not an independent server-file hash. The original and memory-reduced hosted evaluator attempts both exceeded 512 MB. Evaluation is now disabled; hosted FID/IS computation remains incomplete.

## Sample quality

Galleries: `samples.png` (64 prior samples) and `reconstructions.png` (32 test
pairs) for the VAE; a 32-sample DDIM grid and a denoising trajectory for the DDPM.

Informal visual inspection of the shared seeded galleries (AI-assisted, with Emma supplying the displayed images):
both produce mostly recognisable digits. VAE output is softer and some samples
are ambiguous between digits; reconstructions keep identity in most pairs but
blur fine strokes. DDPM strokes are sharper, with some broken or non-digit
shapes. This is not a measurement, and no diversity or memorisation check has
been done.

## Test-set evaluation

| Model | FID (95% interval), lower is better | Inception Score (95% interval) |
|---|---|---|
| VAE (run 2) | 21.2520 [20.6870, 21.8170] | 2.1072 [2.0866, 2.1277] |
| Selected DDPM epoch 75, 50-step DDIM, EMA (run 4) | 4.1884 [3.9578, 4.4190] | 2.0758 [2.0574, 2.0942] |

Measured with torch-fidelity using 10,000 generated and 10,000 official test images, fixed seeds, preprocessing and checkpoint hashes. Records are available for [VAE](docs/assets/evaluation_vae.json) and [DDPM](docs/assets/evaluation_ddpm.json). Emma persisted these selected results to runs 2 and 4. The earlier epoch-50 run-3 results are preserved in [archived evaluation](docs/assets/evaluation_ddpm_epoch50.json). Intervals are point ± 1.96 × bootstrap standard deviation (200 FID, 1,000 IS resamples); they do not correct finite-sample bias or quantify training-seed variability. The DDPM values describe 50-step DDIM, not ancestral DDPM.

Both metrics use an ImageNet-trained InceptionV3, far from 28x28 digits. IS is
not digit accuracy and does not compare against MNIST. Both depend on sample
count, and neither detects memorisation.

## Sampling speed evidence

The [historical matched CPU baseline](docs/assets/timing_cpu_per_image_epoch50.json) covers VAE run 2 and **epoch-50 DDPM run 3**, not selected run 4. Generation plus PNG encoding averaged 0.2078 and 246.0952 ms/image respectively (three eight-image trials, one warm-up, per-image mode; no loading/signing/database/network). Run 4 has no matched sampling-time measurement yet; preserve this distinction in conclusions.

## Intended use

- Teaching and demonstrating VAEs, diffusion sampling, evaluation and provenance.
- **Out of scope:** producing handwriting or figures to be read as genuine;
  training or testing systems that make decisions about people without separate
  validation; natural images or general handwriting; any use that treats a valid
  manifest as proof that content is true or authentic.

## Limitations

- MNIST only: small, centred, size-normalised digits.
- Uploads for reconstruction are converted to grayscale and resized but not cropped or centred
  like MNIST, so real photographs may reconstruct poorly.
- A fixed seed reproduces PNG bytes only on the same machine, torch build and
  thread count.
- The sampling and reconstruction endpoints have no authentication or rate limit
  (a one-generation-at-a-time limit is not a rate limit).
- No watermark, content filter or memorisation test.

## Provenance

Each served sample gets an Ed25519-signed, **C2PA-style** manifest naming the run,
checkpoint hash, seed, settings and image hash
([api/provenance.py](api/provenance.py)). It is **not C2PA compliant**: nothing is
embedded in the PNG, there is no certificate chain or trusted timestamp, and C2PA
tools cannot read it. It shows that a holder of the trusted key signed those
claims, not that the claims are true. See
[what it proves](README.md#what-it-does-and-does-not-prove).

## Data handling

| Item | Stored |
|---|---|
| Generated sample | SHA-256 of the PNG, seed, settings (including a caller-supplied latent), signed manifest, preview of at most 14x14 pixels. **No full image** |
| Uploaded reconstruction input | SHA-256 only; not publicly readable |
| Reconstruction of an upload | Not stored |
| Model checkpoints | Files on disk; not in the database. The run row holds the checkpoint hash and settings |

The `samples` and `provenance_manifests` tables are publicly readable. A 14x14
preview is often recognisable, so it is **not anonymisation**.

## Legacy template model (not the GenStudio models)

The repository still contains the course template: a separate VAE with a 2-D
latent, trained on synthetic geometric shapes
([api/training.py](api/training.py), [shared/data.py](shared/data.py)).

- `POST /datasets` and `POST /train` are disabled unless
  `GENSTUDIO_ENABLE_LEGACY_WRITES` is set. Its other endpoints (`/generate`,
  `/reconstruct`, `/interpolate`, `/latent_scatter`) are also disabled by default; `/classes` remains read-only.
- Its fitted model is stored in `run_artifacts` as base64-encoded **pickle**, and
  is unpickled when used. Anyone able to write that table could run code on the
  API server. The GenStudio checkpoints do not use this path; they are loaded with
  `weights_only=True`.
- `POST /reconstruct` logs a synthetic image's hash, size and error in
  `image_metadata`.

## Owner

Emma Rogoveanu (sole student contributor). AI assistance is disclosed in [AI-use documentation](docs/AI_USE_DOCUMENTATION.md).
