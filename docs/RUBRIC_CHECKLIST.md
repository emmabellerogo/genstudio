# GenStudio rubric checklist

Updated December 16, 2026 from the actual AIT-204 Topic 7 rubric and available code/artifact/user evidence. No tests or external checks were run for this update. [Verification ledger](VERIFICATION.md) distinguishes code inspection, assistant-reported execution and student-provided live evidence. These are evidence statuses, not predicted grades.

| Criterion | Weight | Status | Evidence and smallest remaining gap |
|---|---:|---|---|
| ELBO and DDPM theory | 12% | Implemented | Concepts contains variational ELBO derivation, KL regularization, forward/reverse equations and noise-MSE derivation linked to actual settings; [theory explanation](THEORY.md) supports the report |
| Models/training/sample quality | 12% | Partial | Both trained and registered; ≥32 galleries and reconstructions included in [assets](VERIFICATION.md#evidence-included-in-the-repository). VAE plateau evidence; DDPM continuation selected epoch 75 under patience 10/min_delta 0.0001 and stopped at 85, supporting practical stopping but not global/distributional convergence. See [evidence](CONVERGENCE_EVIDENCE.md). Hosted side-by-side gallery not yet demonstrated |
| FID/IS/qualitative evaluation | 12% | Largely evidenced; hosted gallery unverified | Full 10,000-image results and intervals persisted to selected runs 2/4; run 3 retained as history. CI run #4 (`4225ce5`) succeeded, including recomputation of the reported point FID/IS from cached outputs (not intervals or image regeneration). Metric failure modes are discussed in README. Current deployed side-by-side gallery and run-4 `/metrics` output not verified |
| Signed provenance/C2PA reasoning | 12% | Demonstrated; discussion included | Real audit/E2E passes; hosted sample lookup verifies trusted signature and stored-row agreement. Full PNG comparison not demonstrated. Explain trusted-key/signature limits in final report |
| Three-cloud deployment/audit | 10% | Demonstrated for principal flows | Render, Streamlit and Supabase connected; epoch-50/run-3 hosted sampling, interpolation, reconstruction, animation panel and audit shown. Run-4 change pushed (`4225ce5`) and Render deployed successfully; served checkpoint not checked. **Unmet:** hosted FID/IS evaluator accepted a 32-image smoke job but ran out of memory (over 512 MB) and did not complete. Graceful cold-start recovery not yet demonstrated |
| Code/CI/failure paths | 10% | Partial for Target | Claude reported 251 offline passes/7 skips; Emma supplied four live audit passes, one E2E pass and six focused regression passes. CI run #4 for `4225ce5` succeeded (all three jobs; Node.js warnings), after two earlier green push runs. Shape, DDPM determinism and manifest tests run in CI; the Supabase retrieve-and-verify test (`tests/test_live_audit.py`) is opt-in and was run by Emma, not by CI. No actual PR run or deployed cold-start recovery evidence; hosted evaluator memory failure; prepared fix needs a new CI run |
| Participation/contribution | 16% | Documented actions; grading not determined | [Contribution statement and task list](CONTRIBUTIONS.md); actual ownership belongs to Emma, substantial AI implementation disclosed. No minimum commit count established by supplied brief/rubric |
| Professional documentation | 8% | In progress | Live UI/API URLs, final metrics, model/dataset cards, protocol, data policy and AI docs included. Report is included in README; individual video link is still missing |
| Ethics | 8% | Written; AI assistance disclosed | [Ethics discussion](ETHICS.md) names realistic harm, C2PA/watermarking limits and governance proposals. ESV verse citation now aligned; project-level worldview reflection is included in README with AI assistance disclosed. Actual watermark implementation is not required |

## Remaining submission items

1. Review, test, commit and push the prepared evaluator memory changes and `scripts/hosted_smoke.py`; confirm a new CI run. Do not assume written code is verified.
2. Get a hosted evaluator run to complete on the free instance, or state the failure as an unmet requirement. Check which DDPM checkpoint the deployed service returns.
3. Generate and inspect the deployed comparison gallery. Explain stopping/convergence without claiming unproved convergence.
4. Supabase project reference is recorded in README.
5. Read and understand the [engineering report](../README.md#engineering-report) and [contribution statement](CONTRIBUTIONS.md); AI assistance is disclosed.
6. Record an individual 3–5-minute video demonstrating working product, theory/implementation and actual contribution; link it from README.
7. Confirm grader access and submit.

## Not additional requirements

The provided brief/rubric does not demand a GAN, numerical hosting/token-cost comparison, extensive latency distributions, shape tables, a particular Git branch or minimum commit count. CI model-metric reproduction is a Target criterion; no equivalent requirement should be invented from earlier feedback. Additional course AI policy, prior instructor feedback and individual-submission permission remain unavailable.
