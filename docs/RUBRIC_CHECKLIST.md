# GenStudio rubric checklist

Updated December 14, 2026 from the actual AIT-204 Topic 7 rubric and available code/artifact/user evidence. No tests or external checks were run for this update. [Verification ledger](VERIFICATION.md) distinguishes code inspection, assistant-reported execution and student-provided live evidence. These are evidence statuses, not predicted grades.

| Criterion | Weight | Status | Evidence and smallest remaining gap |
|---|---:|---|---|
| ELBO and DDPM theory | 12% | Implemented | Concepts contains variational ELBO derivation, KL regularization, forward/reverse equations and noise-MSE derivation linked to actual settings; [theory explanation](THEORY.md) supports the report |
| Models/training/sample quality | 12% | Partial | Both trained and registered; ≥32 galleries and reconstructions included in [assets](VERIFICATION.md#evidence-included-in-the-repository). VAE plateau evidence; DDPM continuation selected epoch 75 under patience 10/min_delta 0.0001 and stopped at 85, supporting practical stopping but not global/distributional convergence. See [evidence](CONVERGENCE_EVIDENCE.md). Hosted side-by-side gallery not yet demonstrated |
| FID/IS/qualitative evaluation | 12% | Partial for Target | Full 10,000-image results and intervals persisted to selected runs 2/4; run 3 retained as history. Hosted warning fix was verified for runs 2/3; run-4 switch remains unverified. Actual reported-metric reproduction in CI is being prepared and is not yet a verified Actions result |
| Signed provenance/C2PA reasoning | 12% | Demonstrated; discussion included | Real audit/E2E passes; hosted sample lookup verifies trusted signature and stored-row agreement. Full PNG comparison not demonstrated. Explain trusted-key/signature limits in final report |
| Three-cloud deployment/audit | 10% | Demonstrated for principal flows | Render, Streamlit and Supabase connected; epoch-50/run-3 hosted sampling, interpolation, reconstruction, animation panel and audit shown. Selected epoch-75/run-4 checkpoint/config change is local and awaits push/deployment verification. Protected deployed evaluator was disabled at last verified config; resolve architecture gap. Graceful cold-start recovery not yet demonstrated |
| Code/CI/failure paths | 10% | Partial for Target | Claude reported 251 offline passes/7 skips; Emma supplied four live audit passes, one E2E pass and six focused regression passes. Two green push runs shown. No actual PR run or deployed cold-start recovery evidence |
| Participation/contribution | 16% | Documented actions; grading not determined | [Contribution statement and task list](CONTRIBUTIONS.md); actual ownership belongs to Emma, substantial AI implementation disclosed. No minimum commit count established by supplied brief/rubric |
| Professional documentation | 8% | In progress | Live UI/API URLs, final metrics, model/dataset cards, protocol, data policy and AI docs included. Report is included in README; individual video link is still missing |
| Ethics | 8% | Written; AI assistance disclosed | [Ethics discussion](ETHICS.md) names realistic harm, C2PA/watermarking limits and governance proposals. ESV verse citation now aligned; project-level worldview reflection is included in README with AI assistance disclosed. Actual watermark implementation is not required |

## Remaining submission items

1. Review/execute/deploy the small Target changes currently being prepared; do not assume written code is verified.
2. Resolve the protected evaluator and CI reported-metric reproduction requirements; document limitations honestly.
3. Publish/inspect the comparison gallery and required training evidence. Explain stopping/convergence without claiming unproved convergence.
4. Supabase project reference is recorded in README.
5. Read and understand the [engineering report](../README.md#engineering-report) and [contribution statement](CONTRIBUTIONS.md); AI assistance is disclosed.
6. Record an individual 3–5-minute video demonstrating working product, theory/implementation and actual contribution; link it from README.
7. Confirm grader access and submit.

## Not additional requirements

The provided brief/rubric does not demand a GAN, numerical hosting/token-cost comparison, extensive latency distributions, shape tables, a particular Git branch or minimum commit count. CI model-metric reproduction is a Target criterion; no equivalent requirement should be invented from earlier feedback. Additional course AI policy, prior instructor feedback and individual-submission permission remain unavailable.
