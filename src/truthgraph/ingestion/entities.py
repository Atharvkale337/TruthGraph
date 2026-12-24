from __future__ import annotations

import ast
import re
import textwrap

_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")

_DECORATOR_RE = re.compile(r"(?<![\w.])@[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_CLI_FLAG_RE = re.compile(r"(?<![\w-])--[A-Za-z][A-Za-z0-9_-]*")
_VERSION_RE = re.compile(
    r"(?<![A-Za-z0-9_.])v?\d+\.\d+(?:\.\d+)?(?:[-+][A-Za-z0-9.]+)?(?![A-Za-z0-9_])"
)
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_-])-\d+(?:\.\d+)?[A-Za-z]*(?![A-Za-z0-9_])"
    r"|(?<![A-Za-z0-9_])\d+(?:\.\d+)?[A-Za-z]*(?![A-Za-z0-9_])"
)
_SNAKE_CASE_RE = re.compile(r"(?<![\w.])([A-Za-z][a-z0-9]*(?:_[A-Za-z0-9]+)+)(?![\w])")
_CAMEL_CASE_RE = re.compile(r"(?<![\w.])([A-Z][a-z0-9]*[A-Z][A-Za-z0-9]*)(?![\w])")
_ALL_CAPS_RE = re.compile(r"(?<![\w.])([A-Z][A-Z0-9_]{1,})(?![\w])")
_DOTTED_IDENT_RE = re.compile(
    r"(?<![\w.])([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)(?![\w])"
)
_FUNC_CALL_RE = re.compile(r"(?<![\w.])([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_CODE_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_CAP_TOKEN_RE = re.compile(r"[A-Z][A-Za-z0-9]*")
_WORD_OR_CAP_SPAN_RE = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*)*\b")

_AST_NOISE_NAMES = frozenset(
    {
        "self",
        "cls",
        "args",
        "kwargs",
        "value",
        "values",
        "None",
        "True",
        "False",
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
        "classmethod",
        "staticmethod",
        "property",
    }
)

_CALL_STOPWORDS = frozenset(
    {
        "if",
        "for",
        "while",
        "with",
        "and",
        "or",
        "not",
        "in",
        "is",
        "see",
        "note",
        "example",
        "when",
        "where",
        "return",
        "returns",
        "e",
    }
)

_ENTITY_STOPWORDS = frozenset(
    {
        "A",
        "An",
        "All",
        "Also",
        "Any",
        "As",
        "At",
        "Both",
        "By",
        "Can",
        "Default",
        "Defaults",
        "Each",
        "Example",
        "Examples",
        "For",
        "From",
        "Get",
        "Gets",
        "Here",
        "However",
        "If",
        "In",
        "Into",
        "It",
        "Its",
        "May",
        "Must",
        "New",
        "No",
        "Not",
        "Note",
        "Notes",
        "Old",
        "On",
        "Or",
        "Otherwise",
        "Our",
        "Return",
        "Returns",
        "Remove",
        "Run",
        "See",
        "Set",
        "Sets",
        "Should",
        "Some",
        "That",
        "The",
        "Their",
        "There",
        "Therefore",
        "These",
        "They",
        "This",
        "Those",
        "To",
        "True",
        "False",
        "None",
        "Use",
        "Using",
        "Warning",
        "We",
        "What",
        "When",
        "Where",
        "Which",
        "While",
        "Will",
        "With",
        "You",
        "Your",
        "Add",
        "Before",
        "After",
        "Define",
        "Configure",
        "Check",
        "Pass",
    }
)


def _add_unique(seen: dict[str, None], value: str) -> None:
    cleaned = value.strip()
    if cleaned:
        seen.setdefault(cleaned, None)


def _extract_python_ast_identifiers(code: str, seen: dict[str, None]) -> None:
    try:
        tree = ast.parse(textwrap.dedent(code))
    except SyntaxError:
        return

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _add_unique(seen, alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                _add_unique(seen, node.module)
            for alias in node.names:
                if alias.name != "*" and alias.name not in _AST_NOISE_NAMES:
                    _add_unique(seen, alias.name)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if len(node.name) >= 2 and node.name not in _AST_NOISE_NAMES:
                _add_unique(seen, node.name)
        elif isinstance(node, ast.Attribute):
            if len(node.attr) >= 2 and node.attr not in _AST_NOISE_NAMES:
                _add_unique(seen, node.attr)
        elif isinstance(node, ast.Name):
            if len(node.id) >= 2 and node.id not in _AST_NOISE_NAMES:
                _add_unique(seen, node.id)
        elif isinstance(node, ast.keyword) and node.arg:
            if len(node.arg) >= 2 and node.arg not in _AST_NOISE_NAMES:
                _add_unique(seen, node.arg)


def _extract_inline_code_identifiers(span: str, seen: dict[str, None]) -> None:
    for match in _DECORATOR_RE.finditer(span):
        _add_unique(seen, match.group(0))
    for match in _CLI_FLAG_RE.finditer(span):
        _add_unique(seen, match.group(0))
    for match in _VERSION_RE.finditer(span):
        _add_unique(seen, match.group(0))
    for match in _CODE_IDENT_RE.finditer(span):
        token = match.group(0).strip(".")
        if len(token) >= 2 and token not in _AST_NOISE_NAMES:
            _add_unique(seen, token)


def _extract_fenced_blocks(text: str) -> tuple[list[tuple[str, str]], str]:
    """Extract fenced code blocks using CommonMark-style char/length matching.

    Supports backtick and tilde fences, 4+ backtick fences wrapping nested triple
    backticks, and info strings with extra attributes (e.g. `python title="ex.py"`).
    """
    blocks: list[tuple[str, str]] = []
    outside_lines: list[str] = []
    fence_lines: list[str] = []
    fence_char: str | None = None
    fence_len = 0
    fence_lang = ""

    for line in text.splitlines():
        if fence_char is not None:
            if re.match(rf"^\s*{re.escape(fence_char)}{{{fence_len},}}\s*$", line):
                blocks.append((fence_lang, "\n".join(fence_lines)))
                fence_lines.clear()
                fence_char = None
                fence_len = 0
                fence_lang = ""
            else:
                fence_lines.append(line)
            continue

        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            info = fence_match.group(2)
            # Per CommonMark, backtick fence info strings cannot contain backticks.
            if marker[0] != "`" or "`" not in info:
                fence_char = marker[0]
                fence_len = len(marker)
                info_stripped = info.strip()
                fence_lang = info_stripped.split(None, 1)[0].lower() if info_stripped else ""
                continue

        outside_lines.append(line)

    if fence_char is not None:
        blocks.append((fence_lang, "\n".join(fence_lines)))

    return blocks, "\n".join(outside_lines)


def extract_entities(text: str) -> list[str]:
    """Deterministically extract code symbols, flags, versions, and entity phrases.

    Zero LLM API calls; safe to run on every ingested section and claim.
    """
    seen: dict[str, None] = {}

    fenced_blocks, text_without_fences = _extract_fenced_blocks(text)

    # 1. Explicit code-syntax tokens across prose + fenced blocks
    for match in _DECORATOR_RE.finditer(text):
        _add_unique(seen, match.group(0))
    for match in _CLI_FLAG_RE.finditer(text):
        _add_unique(seen, match.group(0))
    for match in _VERSION_RE.finditer(text):
        _add_unique(seen, match.group(0))

    # 2. Inline code spans
    for match in _INLINE_CODE_RE.finditer(text_without_fences):
        _extract_inline_code_identifiers(match.group(1), seen)

    # 3. Fenced code blocks (Python AST + regex fallback)
    for lang, code in fenced_blocks:
        if lang in {"python", "py", ""}:
            _extract_python_ast_identifiers(code, seen)
        for match in _SNAKE_CASE_RE.finditer(code):
            _add_unique(seen, match.group(1))
        for match in _CAMEL_CASE_RE.finditer(code):
            _add_unique(seen, match.group(1))

    # 4. Bare code identifiers in prose
    prose_no_inline = _INLINE_CODE_RE.sub(" ", text_without_fences)
    for match in _SNAKE_CASE_RE.finditer(prose_no_inline):
        _add_unique(seen, match.group(1))
    for match in _CAMEL_CASE_RE.finditer(prose_no_inline):
        _add_unique(seen, match.group(1))
    for match in _DOTTED_IDENT_RE.finditer(prose_no_inline):
        token = match.group(1)
        if not _VERSION_RE.fullmatch(token):
            _add_unique(seen, token)
    for match in _FUNC_CALL_RE.finditer(prose_no_inline):
        name = match.group(1)
        if len(name) >= 2 and name.lower() not in _CALL_STOPWORDS and name not in _AST_NOISE_NAMES:
            _add_unique(seen, name)

    # 5. Capitalized entity phrases (multi-word and single proper nouns)
    for match in _WORD_OR_CAP_SPAN_RE.finditer(prose_no_inline):
        words = [w for w in _CAP_TOKEN_RE.findall(match.group(0)) if w not in _ENTITY_STOPWORDS]
        if not words:
            continue
        _add_unique(seen, " ".join(words))

    return list(seen.keys())


def extract_code_and_numeric_tokens(text: str) -> set[str]:
    """Extract case-sensitive code tokens, CLI flags, versions, and numbers.

    Used by the diff engine's noise filter so edits changing code identifiers,
    string arguments inside code spans, flags, or numeric values are never
    dismissed as typo/whitespace noise.
    """
    tokens: set[str] = set()

    fenced_blocks, text_no_fences = _extract_fenced_blocks(text)
    for _, block in fenced_blocks:
        normalized_block = re.sub(r"\s+", " ", block).strip()
        if normalized_block:
            tokens.add(f"code:{normalized_block}")

    for match in _INLINE_CODE_RE.finditer(text_no_fences):
        normalized_span = re.sub(r"\s+", " ", match.group(1)).strip()
        if normalized_span:
            tokens.add(f"code:{normalized_span}")

    for match in _DECORATOR_RE.finditer(text_no_fences):
        tokens.add(match.group(0))
    for match in _CLI_FLAG_RE.finditer(text_no_fences):
        tokens.add(match.group(0))
    for match in _VERSION_RE.finditer(text_no_fences):
        tokens.add(match.group(0))
    for match in _NUMBER_RE.finditer(text_no_fences):
        tokens.add(match.group(0))
    for match in _SNAKE_CASE_RE.finditer(text_no_fences):
        tokens.add(match.group(1))
    for match in _CAMEL_CASE_RE.finditer(text_no_fences):
        tokens.add(match.group(1))
    for match in _ALL_CAPS_RE.finditer(text_no_fences):
        tokens.add(match.group(1))
    for match in _DOTTED_IDENT_RE.finditer(text_no_fences):
        tokens.add(match.group(1))
    for match in _FUNC_CALL_RE.finditer(text_no_fences):
        name = match.group(1)
        if len(name) >= 2 and name.lower() not in _CALL_STOPWORDS:
            tokens.add(name)

    return tokens
