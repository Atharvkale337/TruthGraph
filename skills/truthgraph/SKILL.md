---
name: truthgraph
description: Ground technical answers in versioned documentation, verify draft claims with local NLI, and inspect stale or needs-review answers via the TRUTHGRAPH MCP server. Use whenever citing library APIs, checking drafts against upstream docs, or auditing documentation drift.
---

# TRUTHGRAPH

Use the `truthgraph` MCP server to verify documentation claims before presenting them as fact. Do not fabricate API flags, versions, or citations.

## Available Tools

### 1. `ask_verified`
Use when you need a grounded answer to a question over indexed documentation sources.

- `question` (required, non-empty string): The specific technical question to answer.
- `source_filter` (optional `list[str]`): Source UUIDs or `owner/repo` external keys (for example `["pydantic/pydantic"]`).
- `as_of_version` (optional `str`): Pin retrieval and verification to a specific release tag (for example `"v2.10.0"`).

Returns `status`, `answer_text`, `source_versions`, and `claims[]` with per-claim `verification_status`, `nli_score`, and `evidence[]`.

### 2. `verify_claims`
Use to fact-check an existing draft, PR description, comment, or code guide before publishing it.

- `draft_text` (required, non-empty string): The draft text to decompose and verify.
- `source_filter` (optional `list[str]`): Source UUIDs or `owner/repo` keys.
- `track_for_drift` (optional `bool`, default `false`): Leave `false` for one-shot stateless checks. Set `true` only when the user explicitly wants future release-drift alerts on the draft.

### 3. `list_stale_answers`
Use to audit answers and tracked drafts impacted by newer documentation snapshots. This tool is **strictly read-only** and never modifies database state.

- `source_id` (optional `str`): Source UUID or `owner/repo` key.
- `status` (optional enum): `needs_review`, `stale`, `superseded`, `verified_override`, or `archived`.

Returns `items[]` with `old_answer_text`, `repaired_answer_text`, `candidate_text`, `candidate_failure_reason`, `trigger_type`, `reason`, `snapshot_version`, `conflicting_sections`, and `counts_by_status`.

## Interpreting Verdicts

| Status | Meaning | Required Action |
|---|---|---|
| `verified` | All verifiable claims passed local NLI entailment and symbol checks. | Safe to cite with the returned `source_versions` and `section_key`s. |
| `verified_override` | A human reviewer explicitly approved or retained this answer. | Cite clearly as human-reviewed rather than freshly auto-verified. |
| `needs_review` | Evidence conflicts, is uncertain, or auto-repair failed verification. | Do not present as confirmed fact. Surface the conflict and direct the reviewer to the Drift Inbox. |
| `blocked` | Insufficient or unsupported documentation; output failed closed. | State clearly that verified documentation could not confirm the claim. |
| `stale` | A tracked external draft was invalidated by a newer snapshot. | Flag the draft for manual update; TRUTHGRAPH never auto-rewrites external drafts. |
| `superseded` | Replaced by a newer `verified` or `verified_override` child answer. | Prefer the linked `repaired_answer_text` instead of `old_answer_text`. |

## Stdio MCP Configuration

Add the server to your Antigravity, Claude Code, or Cursor MCP configuration (replace paths as needed; configure secrets only via environment variables, never in committed files):

```json
{
  "mcpServers": {
    "truthgraph": {
      "command": "/path/to/truthgraph/.venv/bin/python",
      "args": ["-m", "truthgraph.mcp_server"],
      "env": {
        "DATABASE_URL": "${DATABASE_URL}",
        "LLM_PROVIDER": "gemini",
        "GEMINI_API_KEY": "${GEMINI_API_KEY}",
        "GITHUB_TOKEN": "${GITHUB_TOKEN}"
      }
    }
  }
}
```
