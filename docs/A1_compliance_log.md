# A1 AI Usage Compliance Log

This file is a concise compliance record for the NeuronSpark 2026 writeup package. It is written to clarify AI-use boundaries, not to replace the per-task README declarations.

## Scope

- This log covers writeup preparation and package review for the submitted tasks.
- Per-task README files are the authoritative task-level declarations.
- Final platform submissions, final result files, final agents, final parameters, and platform upload actions remained under team control.
- No commercial API, closed remote model, or hosted agent was used to run official evaluation or to generate the final competition submission files for A1/A1-Open tasks.
- NS-2026-02 is declared separately as A1-Open: a locally deployed open-source Qwen3-4B model was part of the submitted method and generated part of the answer content.
- NS-2026-05 is declared as A1-Open in its README because the submitted method uses local open-source AST embeddings; it does not use commercial API, closed remote model, or hosted agent inference.

## External AI Tools

| Tool | Stage | Use |
| --- | --- | --- |
| Codex | Solution-support / writeup-support | General programming help, concept explanation, documentation organization, path and format checking |
| Claude CLI / `mimo-v2.5-pro` | Post-submission writeup-support only | README wording, evidence organization, package consistency review |
| Local Qwen3-4B via Ollama | NS-2026-02 submitted method | Local A1-Open inference component for answer generation when rules did not directly extract an answer |

## Compliance Boundaries

- During solution development and final submission generation for A1 tasks, and for A1-Open tasks except the explicitly disclosed local open-source model components, external AI assistants were not used to generate the final submitted `results.*`, `agent.py`, or answer archive contents.
- During solution development and final submission generation, external AI assistants were not used as a hidden-test solving service.
- Platform feedback, final scores, SHA256 values, and screenshots were used after submission for documentation consistency checks.
- Post-submission AI assistance was limited to writeup polishing, evidence organization, path correction, archive consistency checks, and wording review.
- Local post-submission commands may read bundled public files for format, reproduction, and SHA256 verification; those checks did not create new platform submissions.
- Package-local path edits only adapt scripts to the final archive directory layout. They do not change algorithms, model logic, features, thresholds, predictions, or submitted results.

## Task-Level Summary

| Task | Official AI level | External AI generated final submission? | Commercial/closed remote model used for final submission? | Notes |
| --- | --- | --- | --- | --- |
| NS-2026-00 | A1 | No | No | Final CSV generated locally by team member |
| NS-2026-01 | A1 | No | No | Final CSV generated locally by team member |
| NS-2026-02 | A1-Open | Local open-source Qwen3-4B generated part of answers | No | Local Ollama model disclosed in README |
| NS-2026-03 | A1 | No | No | Final training/inference/submission run locally |
| NS-2026-04 | A1 | No | No | Final CSV generated locally by team member |
| NS-2026-05 | A1-Open | No | No | Final local pipeline used open-source AST embeddings plus traditional models |
| NS-2026-06 | A1 | No | No | Final CSV generated locally by team member |
| NS-2026-07 | A1 | No | No | Final `agent.py` and `v001.zip` confirmed locally |
| NS-2026-08 | A1 | No | No | Final `agent.py` confirmed locally |
| NS-2026-09 | A1 | No | No | Final JSON generated locally by team member |

## Post-Submission Writeup Assistance

Post-submission AI assistance was used to:

- polish Markdown wording and structure;
- organize screenshots, logs, hashes, and environment evidence;
- check that README files include required fields;
- check archive names, root directories, and hash manifests;
- clarify unrecoverable or non-reproducible items without inventing missing facts.

Post-submission AI assistance was not used to:

- create a new platform submission;
- change saved final prediction contents;
- alter submitted agent behavior;
- invent scores, hashes, screenshots, or environment information.

## Human Verification

The team reviewed the final README files, preserved submission files, screenshots, SHA256 values, and unresolved-risk notes before packaging. Any remaining missing original archive bytes or hidden-judge limitations are documented in `docs/final_writeup_audit.md` and in the relevant task README.
