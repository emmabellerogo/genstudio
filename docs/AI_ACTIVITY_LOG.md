# AI Activity Log — GenStudio

This is a summarized activity record prepared from available evidence, not a verbatim transcript. Dates use America/Phoenix where established; entries spanning several days are intentionally grouped. No exact session times or model versions are invented.

| Date | Tool / actor | Request or activity (summary) | Outcome / verification source |
|---|---|---|---|
| Dec. 8–11, 2026 | Codex + Emma | Inspect assignment/template and guide independent repository setup | Codex read template/rubric; Emma created genstudio and published GitHub repository |
| Dec. 11–12, 2026 | Claude Code + Codex guidance | Add MNIST, VAE and DDPM implementation in bounded steps | Claude reported code/tests; Emma supplied real download, training and gallery evidence |
| Dec. 11–13, 2026 | Claude Code + Emma | Add schema, signed provenance, atomic audit logging and sampling API | Emma supplied live audit and real-model E2E passes after permission/readiness fixes |
| Dec. 13, 2026 | Claude Code and parallel agents | Build evaluation, seven-tab UI, docs and deployment preparation | Supplied Claude export reports 251 offline tests passed / 7 skipped; final evaluation was still running |
| Dec. 13, 2026 | Codex and read-only review agents | Audit against actual rubric; distinguish baseline requirements, Target gaps, optional feedback | File-based findings and supplied execution evidence; no tests or database changes run by Codex |
| Dec. 13, 2026 | Emma with Codex guidance | Configure Render and Streamlit | Emma supplied successful build logs and all-ok Render readiness; Streamlit action reported, browser inference not yet verified |
| Dec. 13, 2026 | Codex | Take over after Claude usage limit; prepare AI disclosure and this log | New docs/AI_USE_DOCUMENTATION.md and docs/AI_ACTIVITY_LOG.md; no tests, Git mutations or deployment |

## Exact request excerpts available in this chat

These are limited verbatim excerpts, not a complete prompt inventory:

- Emma: “we are going to use claude code as the coder but i will do everything else”
- Emma: “also i can have multiple subagents working cause i want to get this done faster.”
- Emma: “You inspect and write code; I run commands.”
- Emma: “Never commit, push, switch branches, discard work, or expose secrets.”
- Emma: “i hit a limit in claude but can contiue in codex. also i need ai documentation here like ive done in all my other projects”

Many of the detailed task prompts Emma sent to Claude were drafted by Codex in this chat. Claude's pasted reports are evidence of reported activity, not independent proof of every claim. Do not fill missing transcript sections from memory or rewrite these summaries as verbatim dialogue.

## Continuation entries

Append further Codex changes, the student's actual execution results, and final verification here. Do not mark pending evaluation, CI, UI flows or submission artifacts complete without evidence.

### December 13, 2026 — hosted verification and permission fix

Emma supplied hosted screenshots showing VAE sampling, eight-frame VAE interpolation, DDPM 50-step DDIM sampling, and a rendered denoising animation panel. A Sample Audit lookup failed with 42501. Codex inspected the read-only query and asked Emma to check effective SELECT grants. Emma supplied samples=true, manifests=true, runs=false and applied `grant select on public.runs to anon`. Her subsequent UI output reports successful trusted-key signature verification and stored-row agreement for sample 2219ba69-d679-4267-8311-39fe517d1079. The UI explicitly says the full image was not checked. Codex recorded the already-applied grant in migration 007. No tests, SQL execution, commits, pushes, or deployments were performed by Codex for this correction.

### December 13, 2026 — evaluation display rounding correction

Emma applied migration 006 and supplied successful persistence output for VAE run 2 and DDPM run 3. The deployed /metrics response contained evaluation history, but run-column floating point values were rounded relative to JSONB (e.g. DDPM FID 5.08689083662722 versus 5.086890836627219). Exact equality prevented protocol metadata attachment. Codex changed only metadata matching to finite-number math.isclose with relative/absolute tolerances of 1e-14 and added regression coverage for the supplied values, genuinely changed metrics, and invalid values. Tests were written but not run by Codex; deployment remains for Emma to perform. No metrics or database records were modified by this fix.

### December 13, 2026 — Target documentation consolidation

A Codex documentation subagent read the actual rubric, current code and existing final evaluation/timing JSONs. It updated README, MODEL_CARD, rubric checklist and AI disclosure; added docs/VERIFICATION.md and docs/CONTRIBUTIONS.md; and copied existing full-run curves/galleries/evaluation records into docs/assets for a fresh clone. Emma's user-provided live evidence and Actions results are explicitly attributed. No tests or evaluation were rerun, no secret files were read, no SQL or deployments were performed, and no commits/pushes were made. Supabase reference, final personal report/video, convergence evidence and new CI/evaluator execution remain unresolved.

The documentation subagent also aligned the ethics draft with the brief-provided Ephesians 4:25 ESV quotation and prepared an evidence-based engineering report review draft. It explicitly marks personal/worldview confirmation pending, labels approximate FID intervals and their bootstrap shift, and avoids claiming DDPM convergence or student-independent authorship. Word counting read the generated text only; no project tests or experiments were run.

### December 13, 2026 — Target implementation work (unexecuted)

At Emma's explicit request to use subagents, Codex split work between a UI lead, CI agent, documentation agent and evaluator/convergence agent. The UI lead added a literal denoising-step slider and persisted metric/local-speed comparison tables (ui/comparison.py, ui/app.py) with tests. The CI agent added scripts/reproduce_metrics.py, two integrity tests, a reported-model-metrics CI job and a manual full-model evaluation workflow. The exporter is not yet run: it must prepare compact actual cached FID statistics/logits before that CI job can pass. Metric recomputation does not claim to regenerate images or confidence intervals. The evaluator agent added opt-in build asset provisioning, hosted work caps and five tests; Render remains on Free and evaluation remains disabled until Emma makes the resource/configuration decision. Docs/CONVERGENCE_EVIDENCE.md records diminishing DDPM improvements without inventing convergence. No agent ran tests, training, installs, downloads, uploads, SQL, Git commits/pushes, branch changes or deployments. All new verification and Git actions remain with Emma.

### December 13, 2026 — finalized README and removed duplicate drafts

Emma requested final documents instead of drafts and supplied 35 passing focused checks. Codex placed the engineering/ethical/worldview report in README, renamed the supporting documents to THEORY.md, ETHICS.md and CONTRIBUTIONS.md, removed the duplicate standalone report draft, updated links and stale statuses, and recorded the nonsecret Supabase project reference from configured project URL when available. Private keys and credential values were not emitted. No personal beliefs, experiences, video link, convergence or CI results were invented. No tests, SQL, Git mutations, uploads or deployments were run. Historical log mentions of earlier drafts remain as a record of actual assistance.

### December 14, 2026 — continued DDPM evaluation and registration metadata

Emma supplied training output for a separate convergence_check copy: resumed from epoch 50, continued through epoch 85, and stopped after ten epochs without EMA validation improvement greater than 0.0001; selected checkpoint epoch 75, EMA loss 0.021201030293107034. Codex inspected matching-seed galleries and the model remained separate from deployed epoch 50. Emma then supplied the completed 10,000-image evaluation: FID 4.1884079630557665 and IS 2.0757640955383483; no new persistence/deployment confirmed yet. Codex found the original config still listed max_epochs50/patience0 after resume and corrected registration to preserve initial settings while using final resume cap and metrics-summary stopping settings. Added an offline regression test, not executed by Codex. No weights, database records, commits, pushes or deployments changed.

### December 14, 2026 — selected epoch-75/run-4 documentation

Emma supplied registration/check results (11 passed) and run-4 persistence promoted=true for evaluation128a9441-5bfa-461d-a0d4-09da17b4d08d. A Codex documentation agent read existing convergence metrics (85 epochs, selected75, patience10/min_delta0.0001) and final10,000-image evaluation (FID4.1884079630557665, IS2.0757640955383483). It updated README/report, model card, rubric checklist, convergence/verification and AI records; preserved old epoch-50 figures/results under archive names; and copied selected epoch-75 figures/result JSON. Old CPU timing remains explicitly epoch-50/run-3 historical evidence, not run-4 performance. Last verified hosted service remains run3 while local run4 checkpoint/config changes await Emma's push. No tests, training, installations, uploads, SQL, Git mutation or deployment were performed for these documentation changes.

### December 14, 2026 — run-4 evidence verified and installed by Emma

Emma supplied 11 passing registration tests, registered selected DDPM epoch 75 as run 4, and persisted evaluation 128a9441-5bfa-461d-a0d4-09da17b4d08d with promoted=true. She then ran three passing CI-exporter tests, exported mixed-source evidence (unchanged VAE plus epoch-75 DDPM, 139.3 MB), and verified actual point metrics: VAE FID21.25198603/IS2.10716939; DDPM FID4.18840796/IS2.07576410. Verification recomputed cached statistics/logits, not images, features or intervals. Emma moved the prior evidence into ignored artifacts/evaluation_evidence_epoch50 and installed the verified new evidence at evaluation_evidence. The next push, CI execution and hosted run-4 deployment are not yet verified. Codex did not execute tests, training, database writes, Git mutations or deployments for this step.

### December 16, 2026 — Claude Code session: hosted memory failure and documentation

Emma reported that commit 4225ce5 was pushed, CI run #4 succeeded (tests, fidelity-fixture, reported-model-metrics; Node.js warnings), Render deployed successfully, and an authenticated 32-images-per-family hosted smoke evaluation was accepted but ran out of memory (over 512 MB), erasing the job record. At Emma's request, Claude Code used Claude subagents. Evaluator memory changes, mocked tests and scripts/hosted_smoke.py were being prepared and are not executed. A documentation subagent (Claude Sonnet 5.5) compared the brief and rubric with the documents and updated README, MODEL_CARD and docs; it ran only read-only shell commands (including a word count) and file edits. No tests, training, evaluations, installs, uploads, database changes, commits, pushes or deployments were performed by that subagent.


### December 16, 2026 — verified gallery and second evaluator memory failure

Emma supplied 36 passing focused evaluation/data tests, deployed commit `14818ea`, ran the smoke client and supplied Render Events confirming a second over-512-MB evaluator failure. She disabled hosted evaluation and supplied successful deployment/liveness output. Her Streamlit screenshots and copied output then demonstrated the 32-per-model live gallery for VAE run 2 and DDPM run 4, plus the matching stored 10,000-image metrics and intervals. Codex updated final documentation to reflect these observations and the unmet hosted-evaluator requirement. This documentation update ran no tests, evaluations, training, installations, database changes, uploads, commits, pushes or deployments. A CI result for `14818ea` and the individual video link remain unverified/missing.


### December 16, 2026 — presentation link supplied

Emma supplied her Loom presentation URL, https://www.loom.com/share/05e8b448a2074400bea55057b7b1c73e. Codex added it to README and updated the contribution/checklist/verification statuses, preserving the remaining hosted-evaluator limitation. The browsing tool could not open the page; video playback, duration, content and grader access were not verified. Codex also removed the optional contact placeholder from the model card. No tests, Git mutations or deployments were run.
