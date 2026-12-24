# TRUTHGRAPH Multi-Agent Division & Mandatory Security Gate

Whenever making changes in the TRUTHGRAPH repository, divide work cleanly across specialist subagents and enforce the post-change security gate:

## 1. Specialist Subagent Ownership
Delegate focused tasks to the matching specialist agent (defined in `.agents/agents/`):
- **`data-ingestion-agent`**: `src/truthgraph/connectors/`, `src/truthgraph/ingestion/`, `src/truthgraph/ml/embeddings.py`, `src/truthgraph/db/`, `alembic/`
- **`verification-ml-agent`**: `src/truthgraph/retrieval/`, `src/truthgraph/ml/nli.py`, `src/truthgraph/llm/`, `src/truthgraph/verification/`
- **`impact-eval-agent`**: `src/truthgraph/domain/state_machine.py`, `src/truthgraph/impact/`, `evals/`
- **`api-ui-agent`**: `src/truthgraph/api/`, `src/truthgraph/mcp_server.py`, `skills/`, `frontend/`

Never run two write subagents on overlapping files in parallel.

## 2. Mandatory Post-Change Security & Test Agent (`security-test-agent`)
After **every** code change (before committing, merging, or declaring a task done):
1. Invoke **`security-test-agent`** to audit the changed diff for secret leaks, prompt-injection bypasses, SQL/XSS/path-traversal sinks, fail-closed regressions, and localhost/CORS hardening.
2. Run `.venv/bin/python .agents/scripts/security_gate.py --full` alongside `.venv/bin/pytest -q`, `.venv/bin/ruff check src tests evals alembic`, and (when `frontend/` changed) `cd frontend && npm test -- --run && npm run build`.
3. The `.agents/hooks.json` `Stop` hook automatically executes `security_gate.py --hook-stop` to block stopping if any static security violation is present.
