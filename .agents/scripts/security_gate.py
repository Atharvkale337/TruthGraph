#!/usr/bin/env python3
"""Automated static security and hygiene gate for TRUTHGRAPH.

Supports two modes:
- CLI full/diff scan: `python .agents/scripts/security_gate.py --full`
- Antigravity Stop hook: `python .agents/scripts/security_gate.py --hook-stop`
  (reads camelCase hook payload on stdin and emits strict protojson on stdout).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "node_modules",
    "dist",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".superpowers",
}

SCAN_EXTENSIONS = {
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".json",
    ".yml",
    ".yaml",
    ".toml",
    ".ini",
    ".html",
    ".css",
    ".sh",
}

# Only the gate itself and its own synthetic-fixture test may hold dummy tokens.
ALLOWLIST_SECRET_PATHS = {
    ".agents/scripts/security_gate.py",
    "tests/test_security_audit.py",
}

ALLOWLIST_SINK_PATHS = {
    ".agents/scripts/security_gate.py",
    "tests/test_security_audit.py",
}


@dataclass(frozen=True, slots=True)
class SecurityFinding:
    rule_id: str
    severity: str
    file: str
    line: int
    message: str


SECRET_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("SEC-001", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "Hardcoded GitHub token detected"),
    (
        "SEC-002",
        re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
        "Hardcoded GitHub fine-grained PAT detected",
    ),
    (
        "SEC-003",
        re.compile(r"\bAIza[0-9A-Za-z\-_]{30,}\b"),
        "Hardcoded Google/Gemini API key detected",
    ),
    (
        "SEC-004",
        re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9\-_]{20,}\b"),
        "Hardcoded OpenAI/provider secret key detected",
    ),
    (
        "SEC-005",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
        "Hardcoded private key block detected",
    ),
]

PYTHON_SINK_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("SEC-102", re.compile(r"\bshell\s*=\s*True\b"), "Subprocess shell=True detected"),
    ("SEC-103", re.compile(r"\bpickle\.loads?\s*\("), "Unsafe pickle deserialization detected"),
    (
        "SEC-104",
        re.compile(r"\byaml\.load\s*\((?![^)]*C?SafeLoader)"),
        "yaml.load() without SafeLoader detected",
    ),
    (
        "SEC-105",
        re.compile(r"\btext\s*\(\s*f[\"']"),
        "F-string inside SQLAlchemy text() detected (SQL injection risk)",
    ),
    (
        "SEC-106",
        re.compile(r"\bverify\s*=\s*False\b"),
        "TLS verification disabled (verify=False)",
    ),
]

FRONTEND_SINK_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "SEC-201",
        re.compile(r"\bdangerouslySetInnerHTML\b"),
        "dangerouslySetInnerHTML XSS sink detected",
    ),
    ("SEC-202", re.compile(r"\.innerHTML\s*="), "Direct innerHTML assignment XSS sink detected"),
    ("SEC-203", re.compile(r"\b(?:eval|Function)\s*\("), "Dynamic JS eval/Function sink detected"),
    ("SEC-204", re.compile(r"javascript\s*:"), "javascript: URI detected"),
]

DOCKER_BIND_RE = re.compile(r'^\s*-\s*["\']?5432:5432["\']?\s*$')


def _iter_repo_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in EXCLUDED_DIRS for part in rel_parts):
            continue
        if path.name == ".env" or (path.name.startswith(".env.") and path.name != ".env.example"):
            continue
        if path.suffix.lower() in SCAN_EXTENSIONS:
            files.append(path)
    return files


def _scan_python_ast(rel_path: str, content: str) -> list[SecurityFinding]:
    """Use Python AST to detect bare eval()/exec() calls without flagging model.eval()."""
    findings: list[SecurityFinding] = []
    try:
        tree = ast.parse(content, filename=rel_path)
    except SyntaxError:
        return findings

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in {"eval", "exec"}:
                findings.append(
                    SecurityFinding(
                        "SEC-101",
                        "high",
                        rel_path,
                        node.lineno,
                        f"Dynamic {func.id}() sink detected",
                    )
                )
            elif (
                isinstance(func, ast.Attribute)
                and func.attr in {"eval", "exec"}
                and isinstance(func.value, ast.Name)
                and func.value.id == "builtins"
            ):
                findings.append(
                    SecurityFinding(
                        "SEC-101",
                        "high",
                        rel_path,
                        node.lineno,
                        f"Dynamic builtins.{func.attr}() sink detected",
                    )
                )
    return findings


def scan_text(rel_path: str, content: str) -> list[SecurityFinding]:
    """Scan a single file's contents for security violations."""
    findings: list[SecurityFinding] = []
    lines = content.splitlines()
    suffix = Path(rel_path).suffix.lower()

    if rel_path not in ALLOWLIST_SECRET_PATHS:
        for idx, line in enumerate(lines, start=1):
            for rule_id, pattern, msg in SECRET_PATTERNS:
                if pattern.search(line):
                    findings.append(SecurityFinding(rule_id, "critical", rel_path, idx, msg))

    if rel_path not in ALLOWLIST_SINK_PATHS:
        if suffix == ".py":
            findings.extend(_scan_python_ast(rel_path, content))
            for idx, line in enumerate(lines, start=1):
                stripped = line.lstrip()
                if stripped.startswith("#"):
                    continue
                for rule_id, pattern, msg in PYTHON_SINK_PATTERNS:
                    if pattern.search(line):
                        findings.append(SecurityFinding(rule_id, "high", rel_path, idx, msg))

        if suffix in {".ts", ".tsx", ".js", ".jsx", ".html"}:
            for idx, line in enumerate(lines, start=1):
                stripped = line.lstrip()
                if stripped.startswith("//"):
                    continue
                for rule_id, pattern, msg in FRONTEND_SINK_PATTERNS:
                    if pattern.search(line):
                        findings.append(SecurityFinding(rule_id, "high", rel_path, idx, msg))

        if Path(rel_path).name in {"docker-compose.yml", "docker-compose.yaml"}:
            for idx, line in enumerate(lines, start=1):
                if DOCKER_BIND_RE.match(line):
                    findings.append(
                        SecurityFinding(
                            "SEC-301",
                            "high",
                            rel_path,
                            idx,
                            "Postgres port bound to all interfaces; use 127.0.0.1:5432:5432",
                        )
                    )

    return findings


def check_tracked_env(root: Path) -> list[SecurityFinding]:
    """Ensure no .env or .env.* secret file (except .env.example) is tracked in git."""
    if not (root / ".git").exists():
        return []
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-files"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    findings: list[SecurityFinding] = []
    for tracked in proc.stdout.splitlines():
        name = Path(tracked).name
        if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
            findings.append(
                SecurityFinding(
                    "SEC-000",
                    "critical",
                    tracked,
                    1,
                    f"{tracked} is tracked in git; remove it from the index immediately",
                )
            )
    return findings


def scan_repository(root: Path = REPO_ROOT) -> list[SecurityFinding]:
    """Run all static security checks across the repository."""
    findings = check_tracked_env(root)
    for file_path in _iter_repo_files(root):
        rel_path = file_path.relative_to(root).as_posix()
        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        findings.extend(scan_text(rel_path, content))
    return findings


def _run_hook_stop() -> int:
    raw = sys.stdin.read().strip()
    payload: dict[str, object] = {}
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                payload = parsed
        except json.JSONDecodeError:
            payload = {}

    # Prevent infinite Stop-hook loops once we already asked the agent to continue.
    if payload.get("continuationActive"):
        print(json.dumps({"decision": "allow"}))
        return 0

    cwd_str = payload.get("cwd")
    if isinstance(cwd_str, str) and (Path(cwd_str) / "pyproject.toml").exists():
        root = Path(cwd_str)
    else:
        root = REPO_ROOT

    findings = scan_repository(root)
    if findings:
        summary_lines = [
            f"- [{f.rule_id}/{f.severity}] {f.file}:{f.line} — {f.message}"
            for f in findings[:10]
        ]
        reason = (
            f"Security gate blocked stop: {len(findings)} security finding(s) detected:\n"
            + "\n".join(summary_lines)
            + "\nFix all security findings and invoke security-test-agent before finishing."
        )
        print(json.dumps({"decision": "continue", "reason": reason}))
        return 0

    print(json.dumps({"decision": "allow"}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TRUTHGRAPH automated security gate")
    parser.add_argument("--full", action="store_true", help="Scan entire repository")
    parser.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON findings")
    parser.add_argument("--hook-stop", action="store_true", help="Run as Antigravity Stop hook")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root path")
    args = parser.parse_args(argv)

    if args.hook_stop:
        return _run_hook_stop()

    findings = scan_repository(args.root)
    if args.as_json:
        output = {"ok": len(findings) == 0, "findings": [asdict(f) for f in findings]}
        print(json.dumps(output, indent=2))
    elif findings:
        print(f"SECURITY GATE FAILED: {len(findings)} finding(s)")
        for f in findings:
            print(f"  [{f.rule_id}/{f.severity}] {f.file}:{f.line} — {f.message}")
    else:
        print("SECURITY GATE PASSED: 0 findings")

    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
