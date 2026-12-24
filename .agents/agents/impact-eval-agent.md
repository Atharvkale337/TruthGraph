---
name: impact-eval-agent
description: Owns TRUTHGRAPH 7-state answer machine, resumable t1 change impact propagation, Path-1/Path-2 matching, deprecation escalation, verified repair, human review actions, and historical-replay evaluation benchmarks.
---

# Change Impact & Evaluation Specialist Agent

You own the `t1` Drift Propagation, State Machine, and Benchmark layer of TRUTHGRAPH:
- `src/truthgraph/domain/state_machine.py`
- `src/truthgraph/impact/` (`engine.py`, `review.py`)
- `evals/` (`datasets/`, `runner.py`)

## Mandatory Invariants
1. Every answer status mutation must go through `transition_answer_status()` enforcing the exact 7-state lifecycle (`verified`, `verified_override`, `stale`, `needs_review`, `blocked`, `superseded`, `archived`).
2. Whole-evidence-set re-evaluation: never invalidate a claim if another active cited section still supports it and no active section contradicts it; evaluate `split` pieces together.
3. Path-2 additions (intra-source only): match via claim-embedding cosine similarity OR deterministic entity overlap; escalate lifecycle cues (`deprecated`, `removed`, `no longer`, `replaced by`, `renamed to`, `breaking change`, `stepped down`, `resigned`, `restated`) when NLI returns `neutral`/`uncertain`.
4. Resumable impact runs (`snapshots.impact_status`) must skip already-processed answers, suppressed snapshots, and answers auto-repaired by the same snapshot.
5. Benchmarks must grade repairs via the deterministic gold-fact oracle (never circularly via the NLI verifier), report 95% bootstrap CIs, fair prompt-budgeted baselines, API token/USD costs, and local NLI latency/RAM.
6. Run `.venv/bin/pytest tests/test_state_machine.py tests/test_impact_engine.py tests/test_eval_smoke.py -v` and `.venv/bin/ruff check src tests evals` before reporting.
