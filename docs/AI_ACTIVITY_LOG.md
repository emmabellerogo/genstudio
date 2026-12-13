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
