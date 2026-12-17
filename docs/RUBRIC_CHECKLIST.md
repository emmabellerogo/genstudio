# GenStudio rubric checklist

Updated December 16, 2026 from the actual AIT-204 Topic 7 rubric and available code/artifact/user evidence. No tests or external checks were run for this update. [Verification ledger](VERIFICATION.md) distinguishes code inspection, assistant-reported execution and student-provided live evidence. These are evidence statuses, not predicted grades.

| Criterion | Weight | Status | Evidence and smallest remaining gap |
|---|---:|---|---|
| ELBO and DDPM theory | 12% | Implemented | Concepts contains variational ELBO derivation, KL regularization, forward/reverse equations and noise-MSE derivation linked to actual settings; [theory explanation](THEORY.md) supports the report |
| Models/training/sample quality | 12% | Demonstrated with stopping limits | Both trained and registered; ≥32 galleries and reconstructions included in [assets](VERIFICATION.md#evidence-included-in-the-repository). VAE plateau evidence; DDPM continuation selected epoch 75 under patience 10/min_delta 0.0001 and stopped at 85, supporting practical stopping but not global/distributional convergence. See [evidence](CONVERGENCE_EVIDENCE.md). December 16 deployed screenshots/output show 32 samples each for VAE run 2 and DDPM run 4 |
| FID/IS/qualitative evaluation | 12% | Demonstrated within reproduction scope | Full 10,000-image results and intervals persisted to selected runs 2/4; run 3 retained as history. CI run #4 (`4225ce5`) succeeded, including recomputation of the reported point FID/IS from cached outputs (not intervals or image regeneration). Metric failure modes are discussed in README. December 16 deployed gallery and stored comparison show runs 2/4 with matching protocols and final values |
| Signed provenance/C2PA reasoning | 12% | Demonstrated; discussion included | Real audit/E2E passes; hosted sample lookup verifies trusted signature and stored-row agreement. Full PNG comparison not demonstrated. Explain trusted-key/signature limits in final report |
| Three-cloud deployment/audit | 10% | Demonstrated for principal flows | Render, Streamlit and Supabase connected; epoch-50/run-3 hosted sampling, interpolation, reconstruction, animation panel and audit shown. December 16 gallery reports 32 samples each for runs 2/4 and matching stored metrics. **Unmet:** both hosted evaluator attempts, including memory-reduced commit `14818ea`, exceeded 512 MB; evaluation was disabled and the service returned Live. Graceful cold-start recovery not yet demonstrated |
| Code/CI/failure paths | 10% | Partial for Target | Claude reported 251 offline passes/7 skips; Emma supplied four live audit passes, one E2E pass and six focused regression passes. CI run #4 for `4225ce5` succeeded (all three jobs; Node.js warnings), after two earlier green push runs. Shape, DDPM determinism and manifest tests run in CI; the Supabase retrieve-and-verify test (`tests/test_live_audit.py`) is opt-in and was run by Emma, not by CI. No actual PR run or deployed cold-start recovery evidence; 36 focused tests passed before deploying `14818ea`, but its hosted evaluator also exceeded 512 MB; its CI result remains unverified |
| Participation/contribution | 16% | Documented actions; grading not determined | [Contribution statement and task list](CONTRIBUTIONS.md); actual ownership belongs to Emma, substantial AI implementation disclosed. No minimum commit count established by supplied brief/rubric |
| Professional documentation | 8% | In progress | Live UI/API URLs, final metrics, model/dataset cards, protocol, data policy and AI docs included. Report and student-supplied Loom presentation link are included in README; confirm video duration/playback and grader access |
| Ethics | 8% | Written; AI assistance disclosed | [Ethics discussion](ETHICS.md) names realistic harm, C2PA/watermarking limits and governance proposals. ESV verse citation now aligned; project-level worldview reflection is included in README with AI assistance disclosed. Actual watermark implementation is not required |

## Remaining submission items

1. Keep the hosted evaluator limitation explicit: two attempts exceeded 512 MB; evaluation is disabled. Stored scores and working sampling do not complete that architecture requirement. No further retries or paid hosting are planned.
2. Confirm the latest CI result for the final submitted commit; CI #4 is verified for `4225ce5`. Do not rerun successful full evaluations.
3. Review the final report and contribution statement. The Loom video link is now in README; confirm its duration is 3-5 minutes, the required product/theory/contribution content is present, and the instructor can play it.
4. Push the final documentation/video link, confirm grader access to repository and links, and submit.

The live 32-per-model comparison gallery, app-reported runs 2/4 and stored metric table were demonstrated on December 16; no repeat gallery check is required solely for this checklist.

## Not additional requirements

The provided brief/rubric does not demand a GAN, numerical hosting/token-cost comparison, extensive latency distributions, shape tables, a particular Git branch or minimum commit count. CI model-metric reproduction is a Target criterion; no equivalent requirement should be invented from earlier feedback. Additional course AI policy, prior instructor feedback and individual-submission permission remain unavailable.
