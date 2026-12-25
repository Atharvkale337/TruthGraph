# Contributing to TRUTHGRAPH

Thanks for your interest in improving TRUTHGRAPH.

## Local Setup

```bash
python3.13 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cd frontend && npm install
```

## Before Opening a Pull Request

Run the security gate, Python tests, linter, and frontend build:

```bash
.venv/bin/python .agents/scripts/security_gate.py --full
.venv/bin/pytest -q
.venv/bin/ruff check src tests evals alembic .agents/scripts/security_gate.py
cd frontend && npm test -- --run && npm run build
```

## Adding a New Source Connector

1. Implement the `SourceConnector` protocol in `src/truthgraph/connectors/` returning a normalized `SnapshotPayload`.
2. Enforce HTTPS-only endpoints, reject `..` path segments, and include source license/attribution metadata.
3. Add mocked `httpx.MockTransport` tests under `tests/`.
4. Register the new `connector_type` in `src/truthgraph/api/schemas.py` and `src/truthgraph/api/app.py`.

## Good First Issues

- Add a GitHub Action workflow template that checks repository README code examples against the latest library release.
- Add live PostgreSQL + `pgvector` integration tests to CI via a `pgvector/pgvector:pg16` service container.
- Add an optional Slack/webhook digest notifier for `needs_review` and `stale` drift events.
- Add benchmark calibration scripts for real `DeBERTa-v3` + `Gemini` / `Ollama` runs on the `dev` split.
