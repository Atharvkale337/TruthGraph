from __future__ import annotations

import keyword
import re
from dataclasses import dataclass

from truthgraph.ingestion.entities import extract_code_and_numeric_tokens

_VERSION_FULL_RE = re.compile(r"^v?\d+\.\d+(?:\.\d+)?(?:[-+][A-Za-z0-9.]+)?$")
_VERSION_SPAN_RE = re.compile(
    r"(?<![A-Za-z0-9_.])v?\d+\.\d+(?:\.\d+)?(?:[-+][A-Za-z0-9.]+)?(?![A-Za-z0-9_])"
)
_NUMBER_FULL_RE = re.compile(r"^-?\d+(?:\.\d+)?[A-Za-z]*$")
_INLINE_IDENT_RE = re.compile(
    r"@[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
    r"|--[A-Za-z][A-Za-z0-9_-]*"
    r"|[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*"
)
_PURE_UPPER_WORD_RE = re.compile(r"^[A-Z]+$")
_TRIVIAL_CODE_WORDS = frozenset(keyword.kwlist) | frozenset(
    {
        "self",
        "cls",
        "args",
        "kwargs",
        "str",
        "int",
        "float",
        "bool",
        "bytes",
        "list",
        "dict",
        "set",
        "tuple",
        "object",
        "type",
        "any",
        "print",
        "len",
        "range",
        "super",
    }
)


@dataclass(frozen=True, slots=True)
class SymbolCheckResult:
    """Outcome of deterministic code-symbol, flag, version, and numeric checking."""

    passed: bool
    missing_symbols: list[str]
    mismatched_numbers: list[str]


def _is_version(token: str) -> bool:
    return bool(_VERSION_FULL_RE.fullmatch(token))


def _is_number(token: str) -> bool:
    return bool(_NUMBER_FULL_RE.fullmatch(token))


def _token_pattern(token: str) -> re.Pattern[str]:
    escaped = re.escape(token)
    if token.startswith("@"):
        return re.compile(rf"(?<![A-Za-z0-9_.]){escaped}(?![A-Za-z0-9_])")
    if token.startswith("--"):
        return re.compile(rf"(?<![A-Za-z0-9_-]){escaped}(?![A-Za-z0-9_-])")
    if _is_version(token) or _is_number(token):
        return re.compile(rf"(?<![A-Za-z0-9_])(?<!\d\.){escaped}(?![A-Za-z0-9_]|\.\d)")
    return re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])")


def _extract_required_tokens(claim_text: str) -> tuple[list[str], list[str]]:
    raw_tokens = extract_code_and_numeric_tokens(claim_text)
    expanded: dict[str, None] = {}
    code_span_tokens: set[str] = set()
    for tok in sorted(raw_tokens):
        if tok.startswith("code:"):
            inner = tok[5:]
            for sub in sorted(extract_code_and_numeric_tokens(inner)):
                if not sub.startswith("code:"):
                    expanded.setdefault(sub, None)
                    code_span_tokens.add(sub)
            inner_no_versions = _VERSION_SPAN_RE.sub(" ", inner)
            for match in _INLINE_IDENT_RE.finditer(inner_no_versions):
                ident = match.group(0).strip(".")
                if len(ident) >= 2 and ident not in _TRIVIAL_CODE_WORDS:
                    expanded.setdefault(ident, None)
                    code_span_tokens.add(ident)
        else:
            expanded.setdefault(tok, None)

    real_versions = set(_VERSION_SPAN_RE.findall(claim_text))
    claim_without_versions = _VERSION_SPAN_RE.sub(" ", claim_text)
    symbols: list[str] = []
    numbers: list[str] = []
    for tok in expanded:
        if _is_version(tok):
            if tok in real_versions:
                numbers.append(tok)
        elif _is_number(tok):
            # Skip digits originating only inside an already-tracked version (e.g. v2.0.1).
            if _token_pattern(tok).search(claim_without_versions):
                numbers.append(tok)
        elif tok not in code_span_tokens and _PURE_UPPER_WORD_RE.fullmatch(tok):
            # Skip plain uppercase prose words/acronyms (e.g. NOT, OR, JSON, HTTP) outside code.
            continue
        else:
            symbols.append(tok)
    return symbols, numbers


def verify_code_symbols(claim_text: str, section_texts: list[str]) -> SymbolCheckResult:
    """Verify that code symbols, flags, versions, and numbers appear in evidence."""
    symbols, numbers = _extract_required_tokens(claim_text)
    combined = "\n".join(section_texts)

    missing_symbols = [tok for tok in symbols if not _token_pattern(tok).search(combined)]
    mismatched_numbers = [tok for tok in numbers if not _token_pattern(tok).search(combined)]
    passed = not missing_symbols and not mismatched_numbers
    return SymbolCheckResult(
        passed=passed,
        missing_symbols=missing_symbols,
        mismatched_numbers=mismatched_numbers,
    )
