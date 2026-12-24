"""Automated tests for TRUTHGRAPH workspace subagents, hooks, and security gate."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GATE_PATH = REPO_ROOT / ".agents" / "scripts" / "security_gate.py"


def _load_gate_module():
    spec = importlib.util.spec_from_file_location("truthgraph_security_gate", GATE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_workspace_agents_hooks_and_rules_are_valid() -> None:
    expected_agents = {
        "data-ingestion-agent",
        "verification-ml-agent",
        "impact-eval-agent",
        "api-ui-agent",
        "security-test-agent",
    }
    agents_dir = REPO_ROOT / ".agents" / "agents"
    found = {p.stem for p in agents_dir.glob("*.md")}
    assert expected_agents.issubset(found)

    for name in expected_agents:
        text = (agents_dir / f"{name}.md").read_text(encoding="utf-8")
        assert text.startswith("---\n")
        assert f"name: {name}\n" in text
        assert "description:" in text

    hooks = json.loads((REPO_ROOT / ".agents" / "hooks.json").read_text(encoding="utf-8"))
    assert "security-post-change-gate" in hooks
    stop_handlers = hooks["security-post-change-gate"]["Stop"]
    assert len(stop_handlers) == 1
    assert "security_gate.py --hook-stop" in stop_handlers[0]["command"]

    rules_text = (REPO_ROOT / ".agents" / "rules" / "AGENTS.md").read_text(encoding="utf-8")
    for name in expected_agents:
        assert name in rules_text


def test_security_gate_passes_cleanly_on_repository() -> None:
    gate = _load_gate_module()
    findings = gate.scan_repository(REPO_ROOT)
    assert findings == [], f"Unexpected security findings: {findings}"

    proc = subprocess.run(
        [sys.executable, str(GATE_PATH), "--full", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload == {"ok": True, "findings": []}


def test_security_gate_catches_seeded_vulnerabilities() -> None:
    gate = _load_gate_module()

    secret_sample = (
        'TOKEN = "ghp_1234567890abcdefghij1234567890"\n'
        'KEY = "AIzaSyA123456789012345678901234567890123"\n'
    )
    secret_hits = gate.scan_text("src/truthgraph/bad.py", secret_sample)
    assert {f.rule_id for f in secret_hits} == {"SEC-001", "SEC-003"}

    # Verify PyTorch model.eval() is NOT a false positive, while bare eval() IS caught.
    safe_eval_hits = gate.scan_text(
        "src/truthgraph/ml/safe.py",
        "class M:\n    def eval(self):\n        return self\nm = M()\nm.eval()\n",
    )
    assert safe_eval_hits == []

    py_hits = gate.scan_text(
        "src/truthgraph/unsafe.py",
        'eval(user_input)\nsubprocess.run(cmd, shell=True)\nsession.execute(text(f"SELECT {x}"))\n',
    )
    assert {f.rule_id for f in py_hits} == {"SEC-101", "SEC-102", "SEC-105"}

    fe_hits = gate.scan_text(
        "frontend/src/Unsafe.tsx",
        '<div dangerouslySetInnerHTML={{ __html: raw }} />\nel.innerHTML = raw;\n',
    )
    assert {f.rule_id for f in fe_hits} == {"SEC-201", "SEC-202"}

    docker_hits = gate.scan_text(
        "docker-compose.yml",
        '    ports:\n      - "5432:5432"\n',
    )
    assert {f.rule_id for f in docker_hits} == {"SEC-301"}


def test_stop_hook_blocks_on_findings_and_respects_continuation_active(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='tmp'\n", encoding="utf-8")
    (tmp_path / "leak.py").write_text(
        'SECRET = "ghp_1234567890abcdefghij1234567890"\n', encoding="utf-8"
    )

    blocked = subprocess.run(
        [sys.executable, str(GATE_PATH), "--hook-stop"],
        input=json.dumps({"cwd": str(tmp_path), "continuationActive": False}),
        capture_output=True,
        text=True,
        check=True,
    )
    blocked_out = json.loads(blocked.stdout)
    assert blocked_out["decision"] == "continue"
    assert "SEC-001" in blocked_out["reason"]

    # Must not loop infinitely when continuationActive is already True.
    continued = subprocess.run(
        [sys.executable, str(GATE_PATH), "--hook-stop"],
        input=json.dumps({"cwd": str(tmp_path), "continuationActive": True}),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(continued.stdout) == {"decision": "allow"}
