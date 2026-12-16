# Reproducing the reported model metrics in CI

The main CI workflow has separate checks:

1. Offline behavioral tests use tiny models and mock dependencies.
2. The existing synthetic fixture runs actual torch-fidelity on synthetic input. It does not reproduce model results.
3. `reported-model-metrics` recomputes the **actual final VAE/DDPM point FID and IS**, from all 10,000 generated images' cached Inception outputs and their shared 10,000-image MNIST reference. It uses torch-fidelity 0.4.0's original metric functions, not a replacement formula.

## One-time local export (student runs)

The two source NPZ files are about 233 MB each and cannot be committed as ordinary Git files. Export lossless sufficient statistics instead:

```bash
.venv/bin/python scripts/reproduce_metrics.py export --source artifacts/evaluations/20261213T194250Z-0a1c2c
.venv/bin/python scripts/reproduce_metrics.py verify
```

This writes `evaluation_evidence/`: the original evaluation JSON records, a shared reference mean/covariance, each model's generated mean/covariance and all generated logits, and a SHA-256 manifest. Covariance uses a packed lower triangle to avoid duplicate symmetric entries; float precision is preserved. Each file is required to remain below 95 MB. Expected total size is approximately 100–150 MB, dependent on compression. This is a real repository-size cost, not a model/metric execution cost. Do not commit the original 233 MB NPZ files. If export rejects the file-size limit, stop and report it; do not bypass GitHub limits.

Export does not generate images, extract features, train, contact Supabase, or change persisted metrics. Verify performs two 2048-dimensional FID matrix calculations and two IS calculations. It does not download weights, run inference, or rerun bootstrap intervals.

Review and commit/push the exported evidence with the scripts/workflows only after local verification passes. Otherwise the new workflow intentionally fails with an actionable missing-evidence message. The evidence is committed, and the user confirmed that CI run #4 for commit `4225ce5` succeeded, including `reported-model-metrics`, `tests` and `fidelity-fixture` (with Node.js warnings). That run does not cover changes made after that commit, which need a new run. The manual full-model workflow below is separate.

## Integrity, numerical limits and evidence scope

- SHA-256 checks protect exported bytes against accidental changes relative to the committed manifest. They are not independent proof that extraction was honest.
- Every evaluation names the hash of the committed checkpoint; the verifier checks it.
- Original protocol, counts, preprocessing, reference hashes, sampler and environment remain in the JSON files. Both models must share a comparison key.
- Point FID tolerance is `max(1e-4, 1e-5 * abs(expected))`, allowing small eigensolver differences across Mac/Linux. IS tolerance is `max(1e-9, 1e-9 * abs(expected))`.
- This reproduces the reported **metric computation from cached actual model outputs**. It does not independently reproduce the original image generation, MPS feature extraction or confidence intervals. Do not describe it as an end-to-end inference rerun.

## Optional manual full-model reproduction

`Full model evaluation (manual)` is a workflow_dispatch job. It downloads MNIST and checksum-verified Inception weights, loads the committed checkpoints and generates/evaluates 10,000 images per model on CPU with the same 50-step DDIM protocol. It uploads JSON results for inspection; it never accesses Supabase. Bootstrap is disabled to bound runtime.

It is capped at 180 minutes, has not been run, and CPU/Linux can differ from the original MPS results. The job produces independent results rather than asserting bitwise equality to Mac output. Its runtime and runner memory feasibility are unverified. Running it is a student choice and is not necessary to repeat the already-passing synthetic-fixture check.

## Updating only the DDPM checkpoint

Run 4 selects epoch 75 after the separate continuation stopped at epoch 85. The VAE evaluation is unchanged. This update has been done and committed; the commands record how. A NEW evidence directory was prepared before replacing the previous one:

```bash
.venv/bin/python scripts/reproduce_metrics.py export --source artifacts/evaluations/20261213T194250Z-0a1c2c --ddpm-source artifacts/evaluations/20261215T012133Z-328130 --output evaluation_evidence_next
.venv/bin/python scripts/reproduce_metrics.py verify --evidence evaluation_evidence_next
```

Schema 2 keeps the exact reference feature statistics for each original extraction, verifies matching comparison protocols, and does not rerun image generation or Inception. Original reference pixels/protocol must match; retaining separate floating-point statistics avoids silently substituting one extraction's numerical values for another's. After verification, archive the old evidence under ignored artifacts and move the new directory into evaluation_evidence. Do not push the new checkpoint with the old evidence. Prior run/checkpoint results remain in Supabase and Git history.
