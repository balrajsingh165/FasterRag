# CLAUDE.md

Always-loaded instructions for Claude Code working in the fasterRag repository. Keep this file dense; detail lives in the linked docs. **All documentation lives in `docs/` — this file is the only instruction/doc file kept at repository root (plus README.md).** The one exception is `userdocs/`, the short user guide the documentation site is built from (maintainer instruction, 2026-11-12: "keep only meaningful docs to user"). It summarises and links to `docs/`; add detail to `docs/`, and touch `userdocs/` only when a user-facing behaviour changes.

## Project overview

fasterRag is a FastAPI-based, backend-only, one-stop Retrieval-Augmented Generation (RAG) solution engineered for very, very large datasets. This repository ships the first beta of an all-in-one RAG system whose goal is to be the fastest, most efficient, and most optimized RAG project available (a goal — see the provable-claims policy below). Speed comes from multi-worker parallel processing across ingestion, chunking, embedding, and indexing; maximum chunking quality via a configurable chunking pipeline; and aggressive caching, batching, streaming, and async I/O. Everything is pluggable — any vector database, any embedding model, any LLM provider — selected purely through configuration. The system is operated ONLY through a REST API and a terminal/CLI; a separate, optional, self-hosted observability dashboard exists purely for inspection (Langfuse-like), never for control.

**Current repository state: build phase (Gate C authorized 2026-07-29).** All fourteen slices S1–S14 have landed on `main` (46.6k LOC under `src/`, 86.7k LOC of tests, measured 2026-11-15); S14's own tasks (TASK-0045, TASK-0184) are ticked and the read-only dashboard ships in `observability/dashboard.py`. What is open is D11 export/import (TASK-0079, read side and archive writer landed) and the Pinecone vector-DB adapter (TASK-0049; Qdrant, pgvector, Chroma, Milvus and Weaviate are registered) — [docs/todo.md](docs/todo.md) is the authoritative slice ledger. Code ships only with its tests and doc updates in the same commit series, and a new slice starts only on explicit maintainer authorization.

## Tech stack (approved)

- Python 3.12+
- FastAPI (async endpoints for all I/O-bound operations)
- Pydantic v2 + pydantic-settings (YAML config source + `.env` secrets)
- Uvicorn (dev) / Gunicorn with Uvicorn workers (prod)
- Async task/worker system (queue-decoupled CPU pool + embedding pool)
- Qdrant as the reference vector DB (adapters for Milvus, Weaviate, Pinecone, pgvector, Chroma)
- OpenTelemetry for instrumentation

### DO-NOT-USE

- No control-plane GUI framework of any kind (no Streamlit/Gradio/NiceGUI controlling the RAG; the dashboard is observability-only).
- No secrets in YAML — `config.yaml` never contains credentials; secrets live in `.env` only, referenced by env-var name.
- No ORM-style coupling to a single vector DB — all vendor access goes through the `VectorDBAdapter` interface and factory.

## Commands

- Build: `uv sync --locked --extra dev --python 3.12` — installs exactly `uv.lock` on CI's interpreter, creating or **replacing** `.venv`. `pip install -e ".[dev]"` still works and is what most CI jobs still do, but it resolves afresh every time: measured 2026-11-11, that resolve differs from the lock on 42 of the same 145 packages, and this repo's own dev venv differs on 85 of 170 while running 3.14.7 against CI's 3.12. **No gate can check your machine from CI, so this line is the gate** (TASK-0398).
- Hooks: `pre-commit install` (wires both pre-commit and commit-msg stages; runs fast tests only, not integration/eval)
- Lint: `ruff check .` and `ruff format --check .`
- Typecheck: `mypy src/` (strict; zero errors)
- Test: `pytest` (unit **and** integration — `addopts` excludes only the eval/load/soak/chaos tiers; measured 2026-11-09: a bare run collects the integration tier and zero live-provider probes) / `pytest -m "not integration and not eval and not load and not soak"` (what CI gates every commit on; the two tier exclusions are repeated here because `-m` **replaces** `addopts`' own `-m` rather than intersecting with it, so dropping them runs the 120 s soak on every push) / `pytest -m integration` / `pytest -m eval` (retrieval eval harness; the billed live-provider probes additionally need `FASTERRAG_LIVE_PROVIDER_TESTS=1`)
- Run dev API: `uvicorn fasterrag.api.main:app --reload`
- Run workers: there is no separate worker process. Ingestion runs inside the process that accepts the job — `fasterrag serve`, `fasterrag ingest`, or the Python facade. The `worker` command and the `app.workers` setting were removed on 2026-11-12 because neither did anything; a queue-backed worker is TASK-0130. Do not document one as existing.

## Coding standards

- **Docstrings only.** NO inline comments and NO explanatory comments in code. Comments are permitted in EXACTLY two cases:
  - Super-critical flag: `# CRITICAL: <why this must not change>`
  - Blocker/pending marker: `# TODO: <what remains>` or `# BLOCKED: <blocker + ticket/date>`
  - A marker may open a block: `#` lines immediately following a `# CRITICAL:`/`# TODO:`/`# BLOCKED:` line continue that marker and are part of it.
- Every module, class, and public function gets a docstring. Docstrings explain what and why; code explains how. **Function, method and class docstrings are at most four lines**; longer reasoning belongs in [docs/code-notes.md](docs/code-notes.md), which `scripts/trim_docstrings.py` maintains. Module docstrings are exempt.
- Full type hints everywhere; `mypy --strict` must pass. Any `# type: ignore` requires an adjacent `# CRITICAL:` justification.
- **Typed error taxonomy is mandatory.** No bare `except`, no silently swallowed exceptions, anywhere, ever. Every caught exception is either handled with a logged correlation/trace id or rethrown. Hierarchy in [docs/reliability.md](docs/reliability.md).
- API errors are RFC 9457 `application/problem+json` with a stable machine-readable `code` field — never generic 500s without a problem body.
- Async-first: all I/O paths are `async`; CPU-bound work goes to worker pools, never the event loop.
- Routers contain zero business logic; services orchestrate; adapters isolate vendors. See [docs/structure.md](docs/structure.md).
- Risky features (auto-provisioning, autopilot, dashboard) ship behind config flags defaulting to `false`.

## Git standards

- **Conventional Commits, single line only.** `<type>(<optional scope>): <description>`, max 100 chars, no body, no trailers. Types: `build`, `chore`, `ci`, `docs`, `feat`, `fix`, `perf`, `refactor`, `revert`, `style`, `test`. Use `<type>!:` for a breaking change. Enforced by `scripts/check_commit_message.py` (commit-msg hook + CI).
- **Absolutely NO Claude/AI attribution in commits** — no `Co-Authored-By: Claude`, no `Generated with Claude Code`, no AI signatures.
- **Branch and open a PR for reviewable work** (maintainer instruction, 2026-10-28, superseding the trunk-only rule of 2026-07-30). Small fixes may still land directly on `main`; anything a reviewer would want to see as a unit goes through a PR, which is also what TASK-0098's branch protection will require. Every commit must leave its branch green — lint, types, and tests pass before it is made.
- Commit frequently — small, coherent, revertable commits. Tag slice boundaries (`v0.x.0-sN`) during the build phase.

## Incremental shipping discipline

- Ship small OR large features continuously, committing in the middle of work, so the repo can always be reverted (`git revert` / `git checkout <sha>`) if a change goes bad.
- Every commit must leave documentation (and later, code) in a coherent state.
- No big-bang changes: no increment may exceed a reviewable size.

## Provable-claims policy (permanent)

- **A claim without a measurement is a bug.** Every "fastest", "most reliable", "best" in any doc or commit must trace to an entry in the benchmark ledger ([docs/benchmarks.md](docs/benchmarks.md)) — claim, method, dataset, hardware, date, numbers, commit hash — or be rewritten as a goal ("targets sub-second p95 retrieval").
- "Fastest" may only be claimed relative to a named baseline we measured ourselves, with the harness committed to this repo.
- Periodically grep docs for superlatives and verify each is ledger-linked; unlinked ones are bugs — file them in [docs/todo.md](docs/todo.md).

## Task tracking

- [docs/todo.md](docs/todo.md) is the ONLY task file. Never create any other todo/task/tracking file. When completing a task, tick it and append `— ✅ YYYY-MM-DD`; ticked entries are append-only and frozen.
- [docs/blockers.md](docs/blockers.md) is a **read-only view** of the blocked subset, added on maintainer instruction (2026-08-03) because a blocker buried mid-ledger is a blocker nobody sees. It creates no tasks and tracks nothing: every entry cites a `TASK-` id that already exists in todo.md. Never add an entry there without one, and delete the entry when the blocker clears.
- [docs/task-briefs.md](docs/task-briefs.md) is **implementation guidance keyed by `TASK-` id**, added on maintainer instruction (2026-11-12) so that a contributor with no memory of this repository can finish a task. It is not a task file: it holds no checkbox and no status, every brief cites an id that already exists in todo.md, and **a brief is deleted in the commit that ticks its task**. Its §0.4 lists the tests and gates that fire when you add a config key, route, CLI flag, error code or facade method — read it before adding any of those.
- **Taking a task:** read its entry in todo.md, its brief, and the category's bar in the scorecard (§4); write the failing test first; run the whole local gate set (task-briefs.md §0.3) before committing; tick the task, delete the brief, update the changelog and the reference page in the same commit series; re-score the scorecard row only if a defect is closed *and* proven. A finding marked NOT VERIFIED is reproduced before it is fixed.

## Folder boundaries (sensitive — change only with explicit task authorization)

- `config/` loaders and schema — validation contract for the whole system; fail-fast behavior must not be weakened.
- `adapters/` — vendor isolation boundary; never leak vendor types outside an adapter.
- Provisioning code (Langfuse/Grafana/Qdrant auto-setup) — must remain config-driven with zero application-code changes at toggle time, and gated by `fasterrag doctor`.
- `.env`, `.env.*` — never read, print, or commit secret values.

## Pointers (all under docs/)

- [quickstart.md](docs/quickstart.md) — zero-to-answered-query walkthrough (CLI, Python, REST)
- [how-to-use.md](docs/how-to-use.md) — post-release user manual for the published package
- [internals.md](docs/internals.md) — spec→module→proof map, lifecycle traces, extension recipes
- [rebuild-playbook.md](docs/rebuild-playbook.md) — build order + trap registry to reproduce the system from docs
- [verification.md](docs/verification.md) — tiered acceptance procedure proving a checkout matches the docs
- [release.md](docs/release.md) — release procedure + the confidence threshold that authorizes it
- [release-readiness.md](docs/release-readiness.md) — release confidence assessment (re-derived at each release decision)
- [scope.md](docs/scope.md) — vision, goals, non-goals, pain-point catalogue
- [structure.md](docs/structure.md) — repository layout and layer responsibilities
- [data-model.md](docs/data-model.md) — canonical entity schemas and invariants (never invent fields)
- [prompts.md](docs/prompts.md) — the four LLM call-site contracts (P1–P4)
- [cookbook.md](docs/cookbook.md) — configuration recipes
- [troubleshooting.md](docs/troubleshooting.md) — symptom → cause → fix
- [migration-guide.md](docs/migration-guide.md) — arriving from another RAG framework
- [flow.md](docs/flow.md) — end-to-end Mermaid flows
- [architecture.md](docs/architecture.md) — components, workers, adapters, scaling, fault tolerance
- [python-api.md](docs/python-api.md) — importable package surface (`pip install fasterrag`), standalone components, plugin contract
- [differentiators.md](docs/differentiators.md) — the twelve flagship capabilities (uniqueness contract)
- [reliability.md](docs/reliability.md) — reliability doctrine, error taxonomy, resilience patterns
- [failure-modes.md](docs/failure-modes.md) — FMEA table
- [slo.md](docs/slo.md) — SLIs, SLO targets, error budget policy
- [disaster-recovery.md](docs/disaster-recovery.md) — backups, restore drill, RPO/RTO
- [config-reference.md](docs/config-reference.md) — full `config.yaml` schema
- [api-reference.md](docs/api-reference.md) — REST endpoints + RFC 9457 error model
- [cli-reference.md](docs/cli-reference.md) — terminal commands
- [observability.md](docs/observability.md) — dashboard, metrics, Langfuse/Grafana provisioning
- [deployment.md](docs/deployment.md) — self-hosting, Docker, sizing, revert playbook
- [security.md](docs/security.md) — secrets, auth, multi-tenancy, supply chain
- [testing-strategy.md](docs/testing-strategy.md) — testing pyramid, eval harness, CI gates
- [performance.md](docs/performance.md) — performance goals and measurement methodology
- [benchmarks.md](docs/benchmarks.md) — the benchmark ledger (backs every claim)
- [blockers.md](docs/blockers.md) — what is waiting on a human decision, a review, or hardware
- [engineering-scorecard.md](docs/engineering-scorecard.md) — **read before taking any task**: the scoring rubric, the evidence behind the current score, what a 90 requires per category, the working rules, and the order of work
- [engineering-audit.md](docs/engineering-audit.md) — the audit behind the score (2026-11-11): method, findings per category, what each stage of work is expected to be worth, release readiness
- [task-briefs.md](docs/task-briefs.md) — **read before starting a task**: one step-by-step brief per open task (where the code is, what to change, tests to write, traps), plus the tripwire table of gates
- [integrations.md](docs/integrations.md) — supported providers and how config enables them
- [glossary.md](docs/glossary.md) — canonical terminology; use these meanings exactly
- [references.md](docs/references.md) — external evidence sources backing every sourced claim
- [archive-format.md](docs/archive-format.md) — portability archive specification (D11)
- [CONTRIBUTING.md](docs/CONTRIBUTING.md) — contributor rules
- [CHANGELOG.md](docs/CHANGELOG.md) — Keep a Changelog + SemVer
- [docs/adr/](docs/adr/) — Architecture Decision Records (MADR)

## DO NOT

- Do NOT start a new build slice without explicit maintainer authorization; within an authorized slice, ship code only together with its tests and doc updates.
- Do NOT document a capability as shipped before its code lands — specified-but-unbuilt behavior must carry an explicit status note and an open task.
- Do NOT create more than one todo file. `docs/blockers.md` is a view over todo.md, not a second one — it may never hold a task that todo.md does not. `docs/task-briefs.md` is guidance over todo.md under the same rule: no brief without an existing id, no status, and no brief for a ticked task.
- Do NOT add Claude/AI attribution or trailers to commits.
- Do NOT use multi-line commit messages.
- Do NOT add inline/explanatory comments except the two allowed cases (`# CRITICAL:`; `# TODO:` / `# BLOCKED:`).
- Do NOT build any GUI for controlling the RAG (dashboard is observability-only).
- Do NOT store secrets in `config.yaml` (secrets live in `.env` only).
- Do NOT make application-code changes as part of enabling an integration toggle (provisioning is config-only).
- Do NOT publish an unmeasured performance or uniqueness claim anywhere.
- Do NOT let Autopilot auto-apply configuration changes (suggest-only, human approves).
- Do NOT swallow exceptions, use bare `except`, or return generic 500s without a problem+json body.
- Do NOT skip, merge, or reorder gates (A: audit → B: doc hardening → C: build slices).

## AI coding rules (Keystone)

The organisation-wide AI coding rules are generated into `AGENTS.md` by Keystone; do not edit that file. Read it alongside this one.

@AGENTS.md
