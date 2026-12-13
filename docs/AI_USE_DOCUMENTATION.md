# AI Use Documentation — GenStudio

Prepared December 13, 2026 (America/Phoenix). This is an evidence-based disclosure draft for Emma Rogoveanu to review, not a reconstructed conversation transcript.

## Project and tools

GenStudio is the AIT-204 Topic 7 / CLC Product 7 generative sampling service. Emma is completing the implementation individually; the assignment brief describes group work. Permission for individual submission has not been established in the evidence reviewed here.

- Claude Code (Anthropic): substantial model, backend, database, test, evaluation, UI, deployment configuration, and documentation assistance. Claude also used parallel agents and reported executing tests and experiments.
- Codex (OpenAI), in this chat: project/template and rubric review, staged task prompts supplied to Claude, explanation, deployment guidance, artifact/log review, and submission audit. Codex used review subagents when Emma explicitly authorized parallel work. Codex subsequently prepared these AI documentation files after Emma requested the transition from Claude Code.
- Specific underlying model names and versions are not established by the available records. Product names must not be mistaken for exact model identities.

AI generated a substantial share of the project code and documentation. Student-authored Git commits do not independently establish manual authorship of their contents. AI-assisted prompt drafting is also part of the disclosed assistance.

## Sources and limits

This disclosure uses the current Codex conversation, Emma's pasted command outputs and images, supplied excerpts/exports of Claude Code work, and read-only inspection of repository files. The prior project's AI_USE_DOCUMENTATION.md was consulted for format only; its facts and transcript quotations are not evidence for GenStudio.

The available Claude export is not confirmed to cover every session. No complete raw Codex transcript has been exported into this repository. This document and AI_ACTIVITY_LOG.md are summaries, not verbatim logs. No missing conversations, timestamps, prompts, results, or personal experiences have been invented. No credentials or private signing keys are included.

## Assistance by phase

| Phase | AI assistance | Student actions/evidence | Limits |
|---|---|---|---|
| Requirements and setup | Codex inspected the original template, assignment brief and actual rubric; recommended MNIST; drafted bounded Claude tasks | Emma copied the template, created/published the repository, created the Python environment, installed dependencies and supplied initial pytest output | Template preserved separately; supplied output is student execution evidence |
| Database | Claude authored additive schema and RPC migrations; Codex reviewed SQL and guided application and permission fixes | Emma created Supabase, applied migrations and supplied RLS/policy query results and live-test output | Migration 006 application/persistence is not established in this record |
| MNIST | Claude implemented seeded loaders and offline tests | Emma ran the download command; output showed 55,000 train / 5,000 validation / 10,000 test images | Download and fixture tests are different evidence |
| VAE | Claude implemented model, training CLI, checkpoints, galleries and tests | Emma ran full CPU training: 100 epochs, selected epoch 90; supplied training output and generated galleries | Training curves and examples do not establish general image quality alone |
| DDPM | Claude implemented U-Net, schedules, DDPM/DDIM samplers, EMA, resume logic, tests and MPS benchmark | Emma ran 50 full-data MPS epochs and generated/shared 32 samples and trajectories | Displayed images used 50-step DDIM from the DDPM-trained model; convergence is not proved by a fixed epoch budget |
| Provenance and API | Claude authored Ed25519 signing, atomic logging and endpoint integration; Codex reviewed and guided live checks | Emma generated the persistent key, configured local secrets, registered runs 2 and 3, and supplied passing live audit and real-model E2E output | In-process TestClient/Supabase evidence is not browser or deployed inference evidence |
| Evaluation | Claude implemented torch-fidelity evaluation, speed measurements, intervals, persistence, CI fixture and documentation; Codex reviewed scope and persistence design | Emma authorized full evaluation; supplied Claude reports and artifacts | 64-image smoke results must not be reported as final results. Final completion/persistence remains unconfirmed here |
| UI and documentation | Claude agents implemented seven tabs and drafted model/dataset cards, theory and ethics; Codex audited requirements | Emma reviewed progress and committed/pushed work | Browser flows, personal report and final worldview reflection require student review; drafts must not be described as independently authored |
| Deployment | Claude prepared checkpoints/configuration; Codex guided Render and Streamlit setup and reviewed supplied logs | Emma configured services/secrets and supplied Render /readyz with database, signing, VAE and DDPM all ok; reported completing Streamlit deployment steps | Streamlit URL and successful hosted sampling were not yet supplied |

## Execution attribution

- Emma supplied initial starter results: 8 passed, 1 skipped; real MNIST download output; full training logs; four passing live audit checks; and one passing real-model E2E test verifying four samples.
- Claude later reported 251 passed, 7 skipped in its integrated offline suite and separate disposable-Postgres migration checks. These are assistant-reported results, not tests executed by Emma or Codex in preparation of this document.
- Codex did not run tests, training, installation, uploads, database changes or deployments while preparing this disclosure. Read-only file commands and documentation writes were performed.
- The supplied Render readiness response confirms readiness at that time. It does not prove sampling performance, UI integration, cold-start recovery, or final metric persistence.

## Student review and responsibility

Emma should confirm the accuracy and completeness of this disclosure before submission and remains responsible for understanding the code and submitted claims. This document does not invent her review experience, individual contribution narrative, or worldview reflection.

The current project brief/rubric reviewed here does not establish a particular AI-log format, transcript completeness rule, or minimum commit count. Any additional course policy must be supplied and checked before claiming compliance.

## Remaining evidence to add

1. Actual Claude Code session exports and any other AI conversations used, with secrets redacted before inclusion. Preserve excerpts as excerpts, not complete logs.
2. Any exact AI model/version information that the tools actually disclose.
3. Final evaluation, persistence, CI and hosted UI results, attributed to who ran them.
4. Any further Codex code changes and verification after this transition.
5. Emma's own confirmed contribution statement and report/video links.
6. Applicable course AI-use policy and any missing AI assistance on other devices/accounts.

See [AI activity log](AI_ACTIVITY_LOG.md). Update both documents as the project changes.
