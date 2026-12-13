# Rubric checklist (AIT-204 Topic 7, "Target" column)

Prepared 2026-12-13 from reading the code and artifacts. No tests, training or
evaluation were run while preparing it; test results below were added afterwards. "Done" means the evidence exists, not
that a grade is assured. Status values: done, partial, pending, not verified.

| Criterion (weight) | Evidence | Status | What remains |
|---|---|---|---|
| ELBO derivation and DDPM forward/reverse (12%) | [THEORY_DRAFT.md](THEORY_DRAFT.md) | partial | AI-assisted draft only. Student to check, rewrite in own words and place where the grader will see it |
| Implementation, training and sample quality (12%) | `api/mnist_vae.py`, `api/mnist_ddpm.py`, `api/train_mnist_*.py`, `api/register_models.py`; `artifacts/mnist_{vae,ddpm}/full/` (64 VAE samples, 32 reconstructions, 32 DDPM samples) | partial | DDPM convergence not shown (best epoch was the last of 50). Galleries are git-ignored and not yet visible in a report or dashboard. Side-by-side gallery in the Evaluation tab: built, mocked tests only |
| Evaluation: FID, IS, qualitative (12%) | `api/evaluation.py`, `api/evaluate.py`, `tests/test_evaluation.py`, `tests/test_live_fidelity.py`, `.github/workflows/ci.yml`, `db/migrations/006_evaluations.sql`, README (protocol and metric failure modes) | pending | Full 10,000-image FID/IS with intervals: **PENDING, no results**. Migration 006 not applied; results not persisted to runs. Side-by-side gallery. CI checks torch-fidelity on a synthetic fixture only, **not** the model metrics, and the workflow is uncommitted so has not run on GitHub |
| Provenance manifest and C2PA reasoning (12%) | `api/provenance.py`, `api/sample_log.py`, migrations 002-003, `GET /provenance/{sample_id}`, README "What it does and does not prove", [ETHICS_DRAFT.md](ETHICS_DRAFT.md) C2PA comparison | partial | Signing, persistence and retrieval are done (live checks below). "Sample Audit" view: built, mocked tests only. Publish the public key / `key_id` in the documentation |
| Three-cloud deployment and Sample Audit (10%) | `render.yaml`, `ui/app.py`, `GET /samples`, thumbnail code `api/thumbnails.py` | pending | **Deployment URLs: PENDING.** UI built, mocked tests only, not checked in a browser; not deployed. Checkpoints are git-ignored and need a way onto Render; `render.yaml` lists no `GENSTUDIO_*` or signing-key variables; free-tier memory and speed unchecked. Hash-and-thumbnail storage is implemented |
| Code execution and functionality (10%) | `tests/`, including `test_ddpm_is_deterministic_for_a_fixed_seed` and outage tests in `tests/test_genstudio_api.py`; `.github/workflows/ci.yml` | partial | Offline suite on 2026-12-13: 251 passed, 7 skipped. CI has not run (uncommitted). Deployed startup and scaling: not verified |
| Participation and contribution (16%) | Git history (4 commits, 2026-12-11 to 2026-12-12, one author); uncommitted work in progress | not verified | Grader's judgement. Student to complete the statements below and commit the work |
| Professional documentation (8%) | [MODEL_CARD.md](../MODEL_CARD.md), [DATASET_CARD.md](DATASET_CARD.md), README (methodology; "Data persisted / not persisted") | partial | **Three URLs: PENDING.** Final metrics. Public key in the README |
| Ethical consideration (8%) | [ETHICS_DRAFT.md](ETHICS_DRAFT.md) | partial | AI-assisted draft. Student to rewrite and add own reflection. Watermarking is described but **not implemented**; governance measures are proposals |

## Checks and who ran them

| Check | Status |
|---|---|
| Real API and Supabase end-to-end, four signed samples (`tests/test_live_e2e.py`) | Run by the student, passed. Does not cover reconstruction, 1000-step DDPM or a deployed server |
| Live audit check (`tests/test_live_audit.py`) | Run by the student, recorded in README 2026-12-12: 4 passed, 1 warning |
| Offline suite | Run by the AI assistant 2026-12-13: 251 passed, 7 skipped |
| Migration 006 in a disposable local Postgres (not Supabase) | Run by the AI assistant 2026-12-13: 45 passed |
| Migrations applied to a fresh Supabase project | Not verified |
| CI on GitHub | Not run |
| Full FID/IS | PENDING |
| UI end to end | Not verified (mocked tests only) |
| Deployed services | PENDING |

## Student to complete

- **Live URLs:** UI **[PENDING]**, API **[PENDING]**, database **[PENDING]**
- **Personal contribution statement:** **[STUDENT MUST WRITE]**
- **Video walkthrough link:** **[STUDENT MUST ADD]** (the rubric asks for this
  from team submissions; confirm with the instructor for an individual one)
