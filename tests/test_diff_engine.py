from __future__ import annotations

import numpy as np
import pytest

from truthgraph.connectors.base import NormalizedSection
from truthgraph.ingestion.diff_engine import (
    compute_content_hash,
    compute_section_diffs,
    normalize_text,
)
from truthgraph.ingestion.entities import extract_code_and_numeric_tokens, extract_entities


def _sec(key: str, content: str, title: str = "Section") -> NormalizedSection:
    return NormalizedSection(
        section_key=key,
        title=title,
        content=content,
        url=f"https://github.com/pydantic/pydantic/blob/v2/{key}",
        metadata={},
    )


def _basis(dim: int, index: int) -> list[float]:
    vec = [0.0] * dim
    vec[index] = 1.0
    return vec


def _unit_at_cosine(base: list[float], ortho: list[float], cosine: float) -> list[float]:
    b = np.asarray(base, dtype=np.float64)
    o = np.asarray(ortho, dtype=np.float64)
    b = b / np.linalg.norm(b)
    o = o / np.linalg.norm(o)
    sin_val = float(np.sqrt(max(0.0, 1.0 - cosine * cosine)))
    return (cosine * b + sin_val * o).tolist()


def test_normalize_and_content_hash_ignore_whitespace_differences():
    a = "Use @validator   to check\n\nfields."
    b = "  Use @validator to check fields.\t"
    assert normalize_text(a) == normalize_text(b)
    assert compute_content_hash(a) == compute_content_hash(b)


def test_exact_text_unchanged_is_omitted():
    old = [_sec("docs/validators.md#overview", "Use @validator for custom checks.")]
    new = [_sec("docs/validators.md#overview", "Use @validator for custom checks.")]
    assert compute_section_diffs(old, new, {}) == []


def test_whitespace_only_edit_emits_noise():
    old = [_sec("docs/validators.md#overview", "Use @validator for custom checks.")]
    new = [_sec("docs/validators.md#overview", "Use  @validator\nfor   custom checks.")]
    diffs = compute_section_diffs(old, new, {})
    assert len(diffs) == 1
    assert diffs[0].diff_type == "noise"
    assert diffs[0].old_keys == ["docs/validators.md#overview"]
    assert diffs[0].new_keys == ["docs/validators.md#overview"]
    assert diffs[0].similarity_score == pytest.approx(1.0)


def test_typo_edit_with_identical_code_and_numbers_emits_noise():
    old_text = (
        "Pydantic runs @validator on incoming field values before returning status_code 200 "
        "to callers in production applications."
    )
    new_text = (
        "Pydantic runs @validator on incomming field values before returning status_code 200 "
        "to callers in production applications."
    )
    diffs = compute_section_diffs(
        [_sec("docs/validators.md#run", old_text)],
        [_sec("docs/validators.md#run", new_text)],
        {},
    )
    assert len(diffs) == 1
    assert diffs[0].diff_type == "noise"
    assert diffs[0].similarity_score is not None
    assert diffs[0].similarity_score >= 0.90


@pytest.mark.parametrize(
    ("old_text", "new_text"),
    [
        (
            "Use @validator to validate a single model field during parsing.",
            "Use @field_validator to validate a single model field during parsing.",
        ),
        (
            "The default maximum request timeout for client connections is 500 milliseconds.",
            "The default maximum request timeout for client connections is 450 milliseconds.",
        ),
        (
            "Configure validation behavior with `mode='before'` on your model class.",
            "Configure validation behavior with `mode='after'` on your model class.",
        ),
        (
            "The default maximum request timeout for client connections is 500ms in production.",
            "The default maximum request timeout for client connections is 450ms in production.",
        ),
        (
            "Keep-alive probes wait 10s before closing an idle HTTP connection pool entry.",
            "Keep-alive probes wait 30s before closing an idle HTTP connection pool entry.",
        ),
        (
            "Return value -1 indicates that no matching record exists in the current snapshot.",
            "Return value 1 indicates that no matching record exists in the current snapshot.",
        ),
    ],
)
def test_code_or_numeric_change_emits_modified_never_noise(old_text: str, new_text: str):
    diffs = compute_section_diffs(
        [_sec("docs/api.md#config", old_text)],
        [_sec("docs/api.md#config", new_text)],
        {},
    )
    assert len(diffs) == 1
    assert diffs[0].diff_type == "modified"
    assert diffs[0].old_keys == ["docs/api.md#config"]
    assert diffs[0].new_keys == ["docs/api.md#config"]


def test_heading_slug_rename_with_identical_content_hash_emits_moved():
    old = [
        _sec(
            "validators.md#validator",
            "Define custom validation logic using Python functions.",
            title="Validator",
        )
    ]
    new = [
        _sec(
            "validators.md#field-validators",
            "Define custom validation logic\n  using Python functions.",
            title="Field validators",
        )
    ]
    diffs = compute_section_diffs(old, new, {})
    assert len(diffs) == 1
    assert diffs[0].diff_type == "moved"
    assert diffs[0].old_keys == ["validators.md#validator"]
    assert diffs[0].new_keys == ["validators.md#field-validators"]
    assert diffs[0].similarity_score == pytest.approx(1.0)


def test_duplicate_identical_moved_sections_match_one_to_one():
    body = "This section is intentionally identical."
    old = [_sec("a.md#one", body), _sec("a.md#two", body)]
    new = [_sec("b.md#one", body), _sec("b.md#two", body)]
    diffs = compute_section_diffs(old, new, {})
    assert len(diffs) == 2
    assert all(d.diff_type == "moved" for d in diffs)
    assert [d.old_keys[0] for d in diffs] == ["a.md#one", "a.md#two"]
    assert [d.new_keys[0] for d in diffs] == ["b.md#one", "b.md#two"]


def test_heading_rename_with_content_edit_above_085_emits_renamed_modified():
    e0, e1 = _basis(4, 0), _basis(4, 1)
    old_key = "validators.md#validator"
    new_key = "validators.md#field-validators"
    diffs = compute_section_diffs(
        [_sec(old_key, "Validate model fields using @validator.")],
        [_sec(new_key, "Validate model fields using @field_validator in v2.")],
        {
            old_key: e0,
            new_key: _unit_at_cosine(e0, e1, 0.89),
        },
    )
    assert len(diffs) == 1
    assert diffs[0].diff_type == "renamed_modified"
    assert diffs[0].old_keys == [old_key]
    assert diffs[0].new_keys == [new_key]
    assert diffs[0].similarity_score == pytest.approx(0.89, abs=1e-5)


def test_heading_rename_below_085_emits_removed_and_added():
    e0, e1 = _basis(4, 0), _basis(4, 1)
    old_key = "validators.md#old"
    new_key = "validators.md#new"
    diffs = compute_section_diffs(
        [_sec(old_key, "Original content about old API.")],
        [_sec(new_key, "Mostly different content about new API.")],
        {
            old_key: e0,
            new_key: _unit_at_cosine(e0, e1, 0.82),
        },
    )
    assert sorted(d.diff_type for d in diffs) == ["added", "removed"]
    removed = next(d for d in diffs if d.diff_type == "removed")
    added = next(d for d in diffs if d.diff_type == "added")
    assert removed.old_keys == [old_key]
    assert removed.new_keys == []
    assert removed.similarity_score is None
    assert added.old_keys == []
    assert added.new_keys == [new_key]
    assert added.similarity_score is None


def test_one_old_split_into_two_new_emits_split_even_when_one_half_exceeds_085():
    e0, e1, e2 = _basis(4, 0), _basis(4, 1), _basis(4, 2)
    old_key = "validators.md#validators"
    new_a = "validators.md#before-validators"
    new_b = "validators.md#after-validators"
    diffs = compute_section_diffs(
        [_sec(old_key, "Before and after validators run on input data.")],
        [
            _sec(new_a, "Before validators run on raw input data."),
            _sec(new_b, "After validators run on parsed model data."),
        ],
        {
            old_key: e0,
            new_a: _unit_at_cosine(e0, e1, 0.88),
            new_b: _unit_at_cosine(e0, e2, 0.81),
        },
    )
    assert len(diffs) == 1
    assert diffs[0].diff_type == "split"
    assert diffs[0].old_keys == [old_key]
    assert diffs[0].new_keys == [new_a, new_b]
    assert diffs[0].similarity_score == pytest.approx((0.88 + 0.81) / 2, abs=1e-5)


def test_two_old_merged_into_one_new_emits_merged_even_when_one_exceeds_085():
    e0, e1, e2 = _basis(4, 0), _basis(4, 1), _basis(4, 2)
    old_a = "config.md#strict-mode"
    old_b = "config.md#coercion"
    new_key = "config.md#type-validation"
    diffs = compute_section_diffs(
        [
            _sec(old_a, "Strict mode disables implicit type coercion."),
            _sec(old_b, "Lax mode coerces compatible input types."),
        ],
        [_sec(new_key, "Strict and lax mode control type coercion.")],
        {
            new_key: e0,
            old_a: _unit_at_cosine(e0, e1, 0.89),
            old_b: _unit_at_cosine(e0, e2, 0.80),
        },
    )
    assert len(diffs) == 1
    assert diffs[0].diff_type == "merged"
    assert diffs[0].old_keys == [old_a, old_b]
    assert diffs[0].new_keys == [new_key]
    assert diffs[0].similarity_score == pytest.approx((0.89 + 0.80) / 2, abs=1e-5)


def test_competing_renames_do_not_produce_false_split():
    # o1 closely matches n1 (0.92), o2 closely matches n2 (0.95),
    # even though o1 also has moderate similarity (0.80) with n2.
    # Build vectors in R^4 satisfying those exact cosines approximately.
    o1 = [1.0, 0.0, 0.0, 0.0]
    n1 = [0.92, float(np.sqrt(1 - 0.92**2)), 0.0, 0.0]
    n2 = [0.80, 0.0, 0.60, 0.0]
    # Pick o2 with dot(o2, n2) ~= 0.95 and small dot(o2, n1)
    # Using projection onto n2 plus orthogonal component in axis 3.
    o2 = (0.95 * np.asarray(n2) + float(np.sqrt(1 - 0.95**2)) * np.asarray([0.0, 0.0, 0.0, 1.0]))
    diffs = compute_section_diffs(
        [_sec("old1", "Section one old."), _sec("old2", "Section two old.")],
        [_sec("new1", "Section one new."), _sec("new2", "Section two new.")],
        {"old1": o1, "old2": o2.tolist(), "new1": n1, "new2": n2},
    )
    assert len(diffs) == 2
    assert all(d.diff_type == "renamed_modified" for d in diffs)
    pairs = {(d.old_keys[0], d.new_keys[0]) for d in diffs}
    assert pairs == {("old1", "new1"), ("old2", "new2")}


def test_true_addition_and_deletion():
    e0, e1 = _basis(4, 0), _basis(4, 1)
    diffs = compute_section_diffs(
        [_sec("docs/old.md#deprecated", "Legacy feature removed.")],
        [_sec("docs/new.md#feature", "Brand new unrelated feature.")],
        {"docs/old.md#deprecated": e0, "docs/new.md#feature": e1},
    )
    assert len(diffs) == 2
    diff_tuples = {
        (d.diff_type, tuple(d.old_keys), tuple(d.new_keys), d.similarity_score) for d in diffs
    }
    assert diff_tuples == {
        ("removed", ("docs/old.md#deprecated",), (), None),
        ("added", (), ("docs/new.md#feature",), None),
    }


def test_missing_embeddings_zero_norm_and_dimension_mismatch():
    old = [_sec("old.md#a", "Alpha content.")]
    new = [_sec("new.md#b", "Beta content.")]
    # Missing embeddings -> graceful removed + added
    diffs = compute_section_diffs(old, new, {})
    assert sorted(d.diff_type for d in diffs) == ["added", "removed"]

    # Zero-norm vectors -> cosine 0.0 -> removed + added
    diffs_zero = compute_section_diffs(old, new, {"old.md#a": [0.0, 0.0], "new.md#b": [1.0, 0.0]})
    assert sorted(d.diff_type for d in diffs_zero) == ["added", "removed"]

    # Dimension mismatch -> loud ValueError
    with pytest.raises(ValueError, match="dimension"):
        compute_section_diffs(old, new, {"old.md#a": [1.0, 0.0], "new.md#b": [1.0, 0.0, 0.0]})


def test_extract_entities_deterministic_zero_llm():
    text = """
    The Pydantic library introduced @field_validator in v2.10.0 to replace @validator.
    Use `Field(max_length=120)` and check `status_code` when running with --strict.
    When calling FastAPI endpoints, see GitHub Actions docs for Python 3.12 compatibility.

    ```python
    from pydantic import BaseModel, field_validator

    class UserModel(BaseModel):
        user_name: str

        @field_validator("user_name")
        @classmethod
        def check_name(cls, value: str) -> str:
            return value
    ```
    """
    entities_first = extract_entities(text)
    entities_second = extract_entities(text)
    assert entities_first == entities_second
    assert len(entities_first) == len(set(entities_first))

    expected_subset = {
        "@validator",
        "@field_validator",
        "Field",
        "status_code",
        "--strict",
        "v2.10.0",
        "3.12",
        "Pydantic",
        "FastAPI",
        "BaseModel",
        "UserModel",
        "user_name",
        "max_length",
        "check_name",
        "GitHub Actions",
    }
    assert expected_subset.issubset(set(entities_first))
    # Sentence-initial stopwords must not pollute entities
    assert "The" not in entities_first
    assert "Use" not in entities_first
    assert "When" not in entities_first


def test_extract_code_and_numeric_tokens_catches_subtle_changes():
    assert extract_code_and_numeric_tokens("Timeout is 500 ms.") != extract_code_and_numeric_tokens(
        "Timeout is 450 ms."
    )
    assert extract_code_and_numeric_tokens("Use @validator.") != extract_code_and_numeric_tokens(
        "Use @field_validator."
    )
    assert extract_code_and_numeric_tokens("Set `mode='before'`.") != (
        extract_code_and_numeric_tokens("Set `mode='after'`.")
    )
    assert extract_code_and_numeric_tokens("Pass --strict flag.") != (
        extract_code_and_numeric_tokens("Pass --lax flag.")
    )
    assert extract_code_and_numeric_tokens("Use @validator with 500 ms.") == (
        extract_code_and_numeric_tokens("Use  @validator  with  500  ms!")
    )
    assert extract_code_and_numeric_tokens("Timeout is 500ms.") != extract_code_and_numeric_tokens(
        "Timeout is 450ms."
    )
    assert extract_code_and_numeric_tokens("Wait 10s.") != extract_code_and_numeric_tokens(
        "Wait 30s."
    )
    assert extract_code_and_numeric_tokens("Returns -1.") != extract_code_and_numeric_tokens(
        "Returns 1."
    )
    utf8_tokens = extract_code_and_numeric_tokens("Encodes payloads using utf-8.")
    assert "-8" not in utf8_tokens
    assert "foo2" not in extract_code_and_numeric_tokens("Variable foo2 holds a value.")
    assert "2" not in extract_code_and_numeric_tokens("Variable foo2 holds a value.")


def test_fenced_code_blocks_tilde_info_string_and_four_backticks():
    tilde_doc = """
    ~~~python
    class TildeSettings:
        retry_limit: int = 3
    ~~~
    """
    assert {"TildeSettings", "retry_limit"}.issubset(set(extract_entities(tilde_doc)))
    assert extract_code_and_numeric_tokens(tilde_doc) != extract_code_and_numeric_tokens(
        tilde_doc.replace("retry_limit: int = 3", "retry_limit: int = 5")
    )

    mkdocs_doc = """
    ```python title="example.py" hl_lines="2"
    def build_client(pool_size: int):
        return pool_size
    ```
    """
    assert {"build_client", "pool_size"}.issubset(set(extract_entities(mkdocs_doc)))
    assert extract_code_and_numeric_tokens(mkdocs_doc) != extract_code_and_numeric_tokens(
        mkdocs_doc.replace("pool_size: int", "pool_size: str")
    )

    nested_doc = """
    ````markdown
    ```python
    class OuterExample:
        nested_flag: bool = True
    ```
    ````
    """
    nested_tokens = extract_code_and_numeric_tokens(nested_doc)
    assert any("OuterExample" in tok and "nested_flag" in tok for tok in nested_tokens)
    assert nested_tokens != extract_code_and_numeric_tokens(
        nested_doc.replace("nested_flag: bool = True", "nested_flag: bool = False")
    )
