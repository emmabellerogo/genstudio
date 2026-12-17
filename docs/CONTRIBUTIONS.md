# Individual contribution evidence and project task list

**Student:** Emma Rogoveanu, sole student contributor. This statement records actions documented in the project chat; it does not claim manual authorship of all code. Claude Code and Codex assistance is disclosed in [AI-use documentation](AI_USE_DOCUMENTATION.md).

## Contribution summary

- Created the separate GenStudio copy, initialized/published the repository, and performed Git commits/pushes.
- Created the Python environment, installed dependencies, downloaded real MNIST and ran verification commands.
- Created Supabase, applied schema migrations and targeted grants, configured ignored credentials and generated the persistent signing key.
- Directed bounded AI coding tasks and reviewed reported results before continuing.
- Ran full VAE CPU training and full DDPM MPS training, generated artifacts, and supplied galleries for review.
- Ran actual Supabase audit and real-model end-to-end checks and supplied their results.
- Registered the trained checkpoints and persisted the final evaluation records to runs 2 and 3; then continued DDPM training to epoch 85, registered the selected epoch-75 checkpoint as run 4 and persisted its evaluation.
- Committed and pushed the selected checkpoint and evidence (`4225ce5`), confirmed its successful CI run and Render deployment, and attempted a hosted smoke evaluation that ran out of memory.
- Configured Render and Streamlit secrets/deployments, supplied readiness output, and exercised hosted sampling, interpolation, reconstruction, animation and audit verification.
- Ran the targeted float-rounding regression checks and supplied green GitHub CI results.
- Ran 36 passing evaluation/data checks, pushed/deployed the memory fix (`14818ea`), and supplied evidence that the second hosted evaluator attempt also exceeded 512 MB; disabled evaluation and confirmed redeployment.
- Demonstrated the live 32-per-model Evaluation gallery for runs 2/4 and the matching stored final metric comparison on December 16.

## Identified project tasks and ownership

| Task | Emma's role / AI assistance | Status in available evidence |
|---|---|---|
| Requirement/rubric review | Emma directed; Codex/Claude analyzed | Completed review; current gaps in rubric checklist |
| Repository/environment/cloud setup | Emma performed; AI guidance | Done |
| MNIST pipeline | Claude implementation; Emma download/check | Done |
| VAE model and training | Claude implementation; Emma full training and image review | Done; evidence published |
| DDPM model and training | Claude implementation; Emma full training and image review | Done; convergence claim remains limited |
| Schema and atomic logging | Claude implementation; Emma SQL and live checks; Codex reviews/fixes | Done for verified used paths |
| Provenance and API | Claude implementation; Emma key/service setup and real checks | Done for demonstrated flows |
| Evaluation/speed | Claude implementation/execution; Emma persistence; Codex review | Final results saved for runs 2/4; no matched run-4 timing |
| Hosted evaluator on Render | AI implementation and prepared memory changes; Emma configuration and smoke attempt | Not completed: original and memory-reduced attempts exceeded 512 MB; evaluation disabled after verified redeployment |
| Streamlit UI | Claude implementation; Emma deployed checks; Codex targeted fixes | Earlier principal flows demonstrated; December 16 live gallery shows 32 images each for runs 2/4 and matching stored metrics |
| CI | Claude implementation; Emma push/results; Codex Target extension | Run #4 for `4225ce5` succeeded, including metric reproduction; CI for `14818ea` not yet supplied |
| Documentation/AI disclosure | Claude/Codex assistance; Emma responsible for submission | In progress |
| Engineering/ethical/worldview report | AI-assisted evidence-based report in README; Emma responsible for the submitted work | Written; AI assistance disclosed |
| Individual 3–5-minute video | Emma recording and explanation | [Loom recording supplied](https://www.loom.com/share/05e8b448a2074400bea55057b7b1c73e); playback, duration and grader access not independently verified |
| Final access/submission | Emma | Pending |

No unperformed work, personal experience or independent authorship is implied by this statement. Git author metadata alone does not establish manual authorship of code.
