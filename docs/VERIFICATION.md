# Verification evidence and limits

Updated December 16, 2026 (America/Phoenix). No tests, training, uploads, SQL or deployment were run while compiling this document. Evidence is attributed below. This is not a claim of exhaustive security, performance or rubric compliance.

## Completed evidence

| Observation | Evidence source | What it establishes / limit |
|---|---|---|
| MNIST download | Emma's terminal output | 55,000 training / 5,000 validation / 10,000 official test images, float32 [B,1,28,28], range [0,1] |
| VAE training | Emma's complete training log and saved curve | 100 epochs, selected epoch 90, validation negative ELBO 98.7943; training wall time about 664 seconds |
| Original DDPM training | Emma's complete training log and saved curve | Epoch-50 run 3, EMA validation MSE 0.0215741; about 5,035 seconds. Historical checkpoint |
| Selected DDPM continuation | Existing convergence_check metrics/manifest and Emma's supplied output | Continued separate copy through epoch 85; patience 10 / min_delta 0.0001 selected epoch 75, EMA 0.0212010, cumulative 10,706.667 seconds. Practical stopping, not global/distributional convergence |
| Offline suite | Claude Code reported result in supplied export | 251 passed, 7 skipped at that checkpoint; small models, mocked database/network isolation. Not live integration proof |
| Audit integration | Emma's terminal output | 4 passed against actual Supabase after permission repair; temporary keys and records |
| Real-model API integration | Emma's terminal output | 1 passed; four signed samples verified through in-process FastAPI and actual Supabase. Not a deployed browser test |
| Float-rounding regression fix | Emma's focused pytest output | 6 passed, 20 deselected, 3 warnings. Codex wrote tests; Emma executed them |
| GitHub CI | Emma's supplied Actions output | Two successful push runs: initial deployment commit 0d81f5d and metadata correction e747f95. PR trigger exists in code; an actual PR run has not been supplied |
| Render readiness | Emma's deployed response | ready=true, database/signing/VAE/DDPM all ok at observation time. Does not measure a cold start or latency distribution |
| Hosted VAE sampling | Emma's Streamlit screenshot | 16 images, seeds 0–15, run 2 |
| Hosted VAE interpolation | Emma's Streamlit screenshot | Eight frames between returned latents of seeds 0 and 1 |
| Hosted DDPM sampling | Emma's Streamlit screenshot | Run 3, seed 0, DDIM 50, eta 0, EMA; recognizable digit |
| Hosted denoising UI | Emma's screenshot | Matching digit and animation panel at frame 10/11. Static screenshot alone does not prove every playback frame |
| Hosted reconstruction | Emma's screenshot | PNG upload returned a recognizable reconstructed 3; MSE 0.00271 for this generated input. Not a generalization study |
| Hosted audit | Emma's copied UI result | Sample 2219ba69-d679-4267-8311-39fe517d1079: trusted-key signature verified and stored row agrees with payload. Full PNG was not checked in this view |
| Final full evaluation | Existing JSON records and full_run.log produced by Claude Code | 10,000 generated per model against the 10,000 official test images; completed in about 3,073 seconds. No rerun for this document |
| Original evaluation persistence | Emma's command outputs | VAE run 2 / evaluation bfcaa1c6-cca0-4d2c-933e-f46cd607a0d1 and original DDPM run 3 / evaluation 80b67d0b-6824-4555-85b9-373ffbdf12e3 promoted=true |
| Selected DDPM run-4 registration and evaluation | Emma's registration/persistence outputs; existing selected evaluation JSON | Run 4; evaluation 128a9441-5bfa-461d-a0d4-09da17b4d08d promoted=true. FID 4.1884, IS 2.0758 with 10,000 images per set. Does not switch hosted checkpoint by itself |
| Registration regression checks | Emma's supplied result | 11 passed. No tests rerun for documentation |
| Hosted metric metadata | Emma's /metrics response and subsequent confirmation | History readable; float rounding prevented metadata linkage, fixed in code; Emma reported warning gone after deployment |
| Cached-metric reproduction (local) | User-confirmed | Passed for both models. Recomputes point metrics from cached outputs; no image regeneration or intervals |
| Selected-model commit and push | User-confirmed; local `main` matches `origin/main` | Commit `4225ce5` holds the selected checkpoint, configuration and evidence |
| GitHub CI run #4, commit `4225ce5` | User-confirmed | `tests`, `fidelity-fixture` and `reported-model-metrics` succeeded, with Node.js warnings. Does not cover changes made after that commit |
| Render deployment after the push | User-confirmed | Deployed successfully, including official MNIST and pinned Inception assets. Does not establish which checkpoint is served |
| Hosted evaluator smoke attempt (both families, 32 images each, bootstrap 0, FID bootstrap 0) | User-confirmed | **Failed to complete:** accepted, then Render reported "Ran out of memory (used over 512MB)"; restart erased the job record. No hosted result |

## Evidence included in the repository

- [VAE ELBO curve](assets/vae_elbo_curve.png), [VAE prior gallery](assets/vae_samples.png), [32 held-out reconstruction pairs](assets/vae_reconstructions.png).
- Selected epoch-75/run-4 [DDPM loss curve](assets/ddpm_loss_curve.png), [32 DDIM samples](assets/ddpm_samples.png), [denoising trajectory](assets/ddpm_trajectory.png). Original epoch-50 files remain under `ddpm_epoch50_*` names.
- [VAE full evaluation record](assets/evaluation_vae.json), [DDPM full evaluation record](assets/evaluation_ddpm.json), [historical epoch-50 CPU per-image timing](assets/timing_cpu_per_image_epoch50.json).

The copied evaluation JSONs are the original local records. Their model.run_id values are null because registration binding is performed by persist_record; the successful persistence output above supplies the binding. They are not raw Supabase exports. No full sample images from the 10,000-image evaluation set or private keys are published here.

![VAE training and validation ELBO](assets/vae_elbo_curve.png)

![DDPM training and validation noise MSE](assets/ddpm_loss_curve.png)

### Local sampling measurement

The VAE and **historical epoch-50 DDPM checkpoint** were measured on the same local Darwin arm64 CPU, PyTorch 2.4.1, four threads, per-image mode, eight images/trial, one warm-up, three timed trials. Generation plus PNG encoding: VAE 0.2078 ms/image (4,812 images/s), DDPM 246.0952 ms/image (4.063 images/s). That epoch-50 DDPM used 50-step deterministic DDIM/EMA. These are not selected run-4 timings; no matched run-4 timing has been recorded. Three repeats are limited evidence. Model loading, signing, database, HTTP and browser overhead are excluded; these are not Render or user-observed page timings. VAE and DDPM training times used different devices and do not establish an intrinsic training-speed ratio.

## Still unverified or incomplete

- A measured cold-start duration, actual post-outage recovery without reload, and deployed latency distributions were not captured. The rubric requires graceful startup behavior, not a new benchmarking campaign.
- Full original PNG comparison in hosted Sample Audit has not been demonstrated.
- **The hosted evaluator has not completed** (memory failure above).
- The current gallery reports VAE run 2 and DDPM run 4. An independent server-checkpoint file hash has not been obtained; the earlier interpolation, reconstruction, animation and audit observations predate this deployment.
- The engineering/ethical/worldview report and contribution evidence are included. Emma supplied her [Loom presentation link](https://www.loom.com/share/05e8b448a2074400bea55057b7b1c73e); playback, duration and content have not been reviewed. The browsing tool could not open the supplied page; this does not establish whether a grader can access it.
- Individual-submission permission and any additional course AI policy have not been supplied.

## December 16 execution evidence supplied by Emma

- Focused evaluation/data tests: **36 passed, 3 warnings, 3.98 seconds**. The lifecycle/order checks use mocked extractors and do not measure actual hosted peak memory.
- Commit `14818ea` was deployed. The smoke client checked the API-reported commit, accepted job `a9b31d8443f94c828ca974f998813103`, and showed generation followed by reference, VAE and DDPM feature extraction. It did not return successful metrics. Render Events confirmed another **over-512-MB memory failure at 2:55 PM MST**.
- Emma disabled `GENSTUDIO_ENABLE_EVALUATION`. Build output confirmed evaluation disabled; the redeployment reached Live and `/livez` returned 200. This is restart/redeployment evidence, not a measured cold-start or complete outage-recovery study.
- At approximately 3:01 PM MST, Emma supplied deployed Streamlit screenshots and copied output: **32 VAE run-2 images and 32 DDPM run-4 images**, seeds 0-31, in the side-by-side Evaluation gallery. The app also displayed matching stored 10,000-generated/10,000-reference metrics: VAE FID21.2520/IS2.1072 and DDPM FID4.1884/IS2.0758, with intervals and matching-protocol confirmation. These are existing stored scores, not a completed hosted computation.
- CI #4 for `4225ce5` remains verified; a CI result for `14818ea` has not been supplied.

## Earlier preparation checks supplied by Emma

- 35 passing focused checks (3 warnings) for UI comparison, CI evidence guards, hosted evaluator configuration and evaluation behavior (before commit `e7da3ad`).
- Before commit `4225ce5`: 11 passing registration checks and 3 passing CI-exporter checks. Run 4 registration and evaluation persistence succeeded. The mixed-source exporter produced 139.3 MB of compact evidence, and its verifier reproduced VAE FID21.25198603/IS2.10716939 and epoch-75 DDPM FID4.18840796/IS2.07576410. The verified evidence is committed in `evaluation_evidence`; the prior version is preserved under ignored artifacts.
