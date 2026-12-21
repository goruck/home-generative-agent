# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Summary

Home Assistant custom integration that uses LangChain/LangGraph to provide a generative AI agent for smart home automation, image analysis, and anomaly detection. Core code lives in `custom_components/home_generative_agent/`, tests in `tests/`.

## Commands

All commands use the `hga/` virtualenv (Python 3.14), managed by the Makefile.

```bash
# Initial setup
make venv        # Create venv
make devdeps     # Install dev dependencies
make testdeps    # Install test dependencies
make runtimedeps # Regenerate requirements_runtime_manifest.txt from manifest.json and install

# Day-to-day
make lint        # Non-mutating: verify manifest is current, ruff format check + ruff check
make format      # Mutating: ruff format
make fix         # Mutating: ruff check --fix
make test        # Run full pytest suite
make typecheck   # pyright --stats

# Run a single test file
PYTHONPATH=$(pwd) hga/bin/pytest tests/custom_components/home_generative_agent/test_foo.py

# Run tests matching a pattern
PYTHONPATH=$(pwd) hga/bin/pytest -k "test_name_pattern"
```

`make lint` fails if `requirements_runtime_manifest.txt` is out of date with `manifest.json`.

`requirements/test.txt` pins Home Assistant, the matching `pytest-homeassistant`, and every package HA itself pins at that version. `python3 scripts/check_ha_versions.py pins` checks them (CI runs it on every PR) and names the versions to bump to; `... latest` checks the newest HA release, betas included. Bump `homeassistant` and the plugin together, never one alone. Test installs (`make testdeps`, CI) run under the pinned HA's `package_constraints.txt`, written by `... constraints <file>`, so packages HA pins but `test.txt` leaves open can't float past HA's version.

## Dependency Workflow

Runtime dependencies are declared in `manifest.json` (the `requirements` array). Do **not** edit `requirements_runtime_manifest.txt` directly — it is auto-generated.

After changing `manifest.json`: run `make runtimedeps` (or `python scripts/gen_manifest_requirements.py`).

## Release Workflow

**Do not cut a release after every merge.** Full policy in [RELEASING.md](RELEASING.md); the rule:

- **Ship immediately, on its own** — regressions from a shipped release, Home Assistant
  compatibility breaks, security/safety failures (a safety gate not actually operating, credential
  exposure), data loss or failure to start, and **features silently doing nothing** (no error
  logged, so users can't report it).
- **Bundle everything else** into a monthly release cut about a week after HA's monthly stable —
  features, enhancements, docs, refactors, dependency bumps, P2/P3 follow-ups.

The test: *if this waits for the next bundle, does something broken stay broken, or does a user
just not get a new thing yet?*

Features: one or two headline features per bundle, picked when the cycle starts, and a feature
cutoff about two weeks before the cut (fixes keep landing until the cut).

Every PR with user-visible behavior adds its entry to the `## [Unreleased]` section of
`CHANGELOG.md` — that is what the next release's notes are built from, so a PR without one is not
finished. Use a GitHub **pre-release** when a reporter needs to field-validate on hardware or a
service you can't reach; HACS only offers those to users who opted into betas.

When closing an issue whose fix is bundled, tell the reporter it's merged, name the release it
ships in, and offer the pre-release.

## Follow-ups: GitHub Issue or TODOS.md

Deferred work goes in exactly one place, never both:

- **GitHub issue** — anything a user could observe or report (bugs, missing or misbehaving
  features), or that a fix PR should close. Issues are searchable by users, auto-close from the
  fix, and give the close-out a place to name the release.
- **`TODOS.md`** — internal hardening, refactors, test gaps, and review findings left unfixed,
  where the context is code-level and no user would search for it. Use the existing entry format
  (What / Why / How to apply / Effort / Priority) under the matching section.

The test: *would a user ever notice this, or look for it?* If yes, file an issue. If a `TODOS.md`
entry turns out to be user-visible, move it to an issue and delete the entry.

## Architecture

### Module Map

- **`agent/`** — LangGraph state machine (`graph.py`), tool implementations (`tools.py`), cross-provider token counting, camera activity tracking
- **`sentinel/`** — Anomaly detection engine: rules evaluation, LLM-based triage & discovery, baseline statistics, notifications, audit trail
- **`snapshot/`** — Authoritative JSON representation of home state (entities + derived context + camera activity); consumed by Sentinel and explain flows
- **`explain/`** — LLM-backed explanation generation and discovery prompt templates
- **`core/`** — Video analysis, DB utilities, schema migrations, face recognition helpers, config subentry resolution, config-entry lifecycle helpers (startup-deferred engine start and camera discovery), shared OpenAI audio-client runtime for the STT/TTS platforms (`openai_endpoint.py`), the OpenAI chat client that never replays reasoning items and the OpenAI-compatible one that tells the stream about reasoning (`openai_client.py`)
- **`flows/`** — Home Assistant config flow subentries (model providers, features, database, STT, TTS, Sentinel); `openai_compatible_endpoint.py` holds the credential steps the STT and TTS flows share
- **`notify/`** — Mobile push + persistent notification dispatch with snooze/action buttons

Top-level platform files: `conversation.py`, `sensor.py`, `image.py`, `stt.py`, `tts.py`, `http.py`, `config_flow.py`.

### Agent Graph (`agent/graph.py`)

LangGraph state machine implementing the conversation agent. Key behaviors: tool-use for entity control and automation creation, token-count-aware message trimming, critical-action PIN verification, PostgreSQL checkpoint persistence.

### Sentinel Pipeline (`sentinel/`)

Layered anomaly detection — each layer is independently optional:

1. **Snapshot** — builds home state JSON
2. **Rules** — deterministic evaluation (static built-in rules + user-approved dynamic rules)
3. **Triage** (optional LLM) — filters low-value alerts; fails open; cannot modify findings
4. **Discovery** (optional LLM) — proposes new rule candidates; advisory only, requires user approval
5. **Baseline** (optional) — statistical anomaly detection via rolling averages
6. **Notifier** — mobile push + persistent HA notifications
7. **Audit** — persists findings, user actions, KPIs

**Safety invariant:** LLM never executes actions or gates safety behavior. All actuation is deterministic.

### Database

PostgreSQL with pgvector extension. Used for:
- LangGraph checkpoint persistence (conversation memory)
- Vector embeddings (semantic search in Sentinel discovery)
- Audit trail storage

Schema migrations are managed in `core/migrations.py`. Dev container spins up a `pgvector_db` service automatically.

### Configuration

Integration uses HA config flow subentries (not the legacy single-entry flow). Features, model providers, database connection, Sentinel, and STT provider are each configured as independent subentries. Global options (system prompt, face-service URL, critical-action PIN) live in the options flow.

## Coding Conventions

- Async-first: use `async_*` HA APIs; use `async_add_executor_job` for blocking work.
- Type checking: pyright in standard mode. All public functions should be typed.
- Linting: ruff with `select = ["ALL"]`; max complexity 25. Tests have relaxed rules (allow untyped fixtures, magic values, private access).
- Update README.md when behavior or configuration changes — it is the primary user documentation.
- `const.py` is the authoritative source for configuration keys, default values, and model specs.

## Skill routing

When the user's request matches a routing rule below, invoke that skill using the Skill
tool as your FIRST action. Do NOT answer directly, do NOT use other tools first.
The skill has specialized workflows that produce better results than ad-hoc answers.
Reviews and PRs are the exception: they are sized to the change, see the two sections below.

Key routing rules:
- Product ideas, "is this worth building", brainstorming → invoke office-hours
- Bugs, errors, "why is this broken", 500 errors → invoke investigate
- QA, test the site, find bugs → invoke qa
- Update docs after shipping → invoke document-release
- Weekly retro → invoke retro
- Design system, brand → invoke design-consultation
- Visual audit, design polish → invoke design-review
- Architecture review → invoke plan-eng-review
- Save progress, checkpoint, resume → invoke checkpoint
- Code quality, health check → invoke health

### Reviews

Pick the review by the size and risk of the diff, not by which skill matches first:

- **Docs-only or trivial** (nothing under `custom_components/`) — no review skill; `make lint`.
- **Small code diff** (roughly under 100 changed lines) that is not on a safety path — the
  built-in `code-review` skill.
- **Larger diffs, or anything touching Sentinel, the critical-action PIN gate, config flows,
  migrations, or model-provider plumbing** — the gstack `review` skill.

If the user names a skill, use the one they named.

Models for a gstack review: dispatch the checklist specialists (testing, maintainability,
security, performance, simplification and the other scope-gated ones) on Sonnet. The adversarial
pass and the Red Team stay on the session's model. If the user names a model, use that one.

### PRs and releases

Do **not** invoke the gstack `ship` skill in this repo. It bumps a `VERSION` file and writes a
CHANGELOG release entry on every PR; this repo has no `VERSION` file and bundles releases.

- **Open a PR** — branch, commit, push, `gh pr create`. Add the `## [Unreleased]` CHANGELOG entry
  when behavior is user-visible. Run `make lint` and, for code changes, `make test` and
  `make typecheck` first.
- **Cut a release** — follow "Cutting a release" in [RELEASING.md](RELEASING.md).
