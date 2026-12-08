# AGENTS.md

## Agent skills

Load the referenced files under `docs/agents/` **on demand only** when running the corresponding skill—do not preload them upfront.

### Issue tracker

GitHub (`zqsrh-AI-infra/Inference`, via `gh` CLI). Read `docs/agents/issue-tracker.md` only when running `/to-spec`, `/to-tickets`, `/triage`, `/implement`, `/implement-spec`, `/wayfinder`, `/code-review`, or `/chief-of-staff`.

### Triage labels

Default five canonical labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). Read `docs/agents/triage-labels.md` only when running `/triage`, `/to-spec`, or `/to-tickets`.

### Domain docs

Single-context layout (`GLOSSARY.md` + `docs/adr/` at repo root). Read `docs/agents/domain.md` only when running `/grill-with-docs`, `/domain-modeling`, `/improve-codebase-architecture`, `/diagnosing-bugs`, `/tdd`, or `/wait-what`.
