from __future__ import annotations

import difflib
import hashlib
import re
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from truthgraph.connectors.base import NormalizedSection
from truthgraph.ingestion.entities import extract_code_and_numeric_tokens

DiffType = Literal[
    "added",
    "modified",
    "moved",
    "renamed_modified",
    "split",
    "merged",
    "removed",
    "noise",
]

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(slots=True)
class SectionDiffRecord:
    """Normalized structural/content diff between two snapshot section sets."""

    diff_type: DiffType
    old_keys: list[str]
    new_keys: list[str]
    similarity_score: float | None = None


def normalize_text(text: str) -> str:
    """Collapse whitespace runs and strip outer whitespace for stable hashing."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def compute_content_hash(text: str) -> str:
    """Return SHA-256 hex digest of whitespace-normalized section content."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def _text_similarity(old_norm: str, new_norm: str) -> float:
    return float(difflib.SequenceMatcher(None, old_norm, new_norm).ratio())


def _cosine_similarity_matrix(
    old_vecs: Sequence[Sequence[float]],
    new_vecs: Sequence[Sequence[float]],
) -> np.ndarray:
    old_arr = np.asarray(old_vecs, dtype=np.float64)
    new_arr = np.asarray(new_vecs, dtype=np.float64)
    if old_arr.ndim != 2 or new_arr.ndim != 2 or old_arr.shape[1] != new_arr.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: old shape {old_arr.shape}, new shape {new_arr.shape}"
        )

    old_norms = np.linalg.norm(old_arr, axis=1, keepdims=True)
    new_norms = np.linalg.norm(new_arr, axis=1, keepdims=True)
    old_unit = np.divide(old_arr, old_norms, out=np.zeros_like(old_arr), where=old_norms > 0)
    new_unit = np.divide(new_arr, new_norms, out=np.zeros_like(new_arr), where=new_norms > 0)
    sim = old_unit @ new_unit.T
    return np.clip(sim, -1.0, 1.0)


def compute_section_diffs(
    old_sections: Sequence[NormalizedSection],
    new_sections: Sequence[NormalizedSection],
    embeddings_by_key: Mapping[str, Sequence[float]] | None = None,
    *,
    rename_threshold: float = 0.85,
    split_merge_threshold: float = 0.78,
    noise_similarity_threshold: float = 0.90,
) -> list[SectionDiffRecord]:
    """Compute rename-, move-, split-, merge-, and noise-aware section diffs.

    Matching order:
    1. Exact `section_key` match -> omit if unchanged; `noise` if whitespace-only
       or high-similarity typo with identical code/numeric tokens; else `modified`.
    2. Exact normalized SHA-256 `content_hash` match -> `moved` (1-to-1 FIFO).
    3. Embedding cosine similarity on remaining sections:
       - `split` (1 old -> >=2 new where each prefers that old, cosine >= 0.78)
       - `merged` (>=2 old -> 1 new where each prefers that new, cosine >= 0.78)
       - `renamed_modified` (greedy 1-to-1, cosine >= 0.85)
    4. Remaining unmatched -> `removed` / `added`.
    """
    embeddings = embeddings_by_key or {}
    diffs: list[SectionDiffRecord] = []

    old_by_key = {sec.section_key: sec for sec in old_sections}
    new_by_key = {sec.section_key: sec for sec in new_sections}

    # 1. Exact section_key matches
    for old_sec in old_sections:
        key = old_sec.section_key
        new_sec = new_by_key.get(key)
        if new_sec is None:
            continue
        if old_sec.content == new_sec.content:
            continue
        old_hash = compute_content_hash(old_sec.content)
        new_hash = compute_content_hash(new_sec.content)
        if old_hash == new_hash:
            diffs.append(
                SectionDiffRecord(
                    diff_type="noise",
                    old_keys=[key],
                    new_keys=[key],
                    similarity_score=1.0,
                )
            )
            continue

        sim = _text_similarity(normalize_text(old_sec.content), normalize_text(new_sec.content))
        old_tokens = extract_code_and_numeric_tokens(old_sec.content)
        new_tokens = extract_code_and_numeric_tokens(new_sec.content)
        if old_tokens == new_tokens and sim >= noise_similarity_threshold:
            diff_type: DiffType = "noise"
        else:
            diff_type = "modified"
        diffs.append(
            SectionDiffRecord(
                diff_type=diff_type,
                old_keys=[key],
                new_keys=[key],
                similarity_score=sim,
            )
        )

    unmatched_old = [sec for sec in old_sections if sec.section_key not in new_by_key]
    unmatched_new = [sec for sec in new_sections if sec.section_key not in old_by_key]

    # 2. Exact content_hash matches (moved)
    new_by_hash: dict[str, deque[NormalizedSection]] = defaultdict(deque)
    for new_sec in unmatched_new:
        new_by_hash[compute_content_hash(new_sec.content)].append(new_sec)

    matched_old_keys: set[str] = set()
    matched_new_keys: set[str] = set()
    for old_sec in unmatched_old:
        old_hash = compute_content_hash(old_sec.content)
        candidates = new_by_hash.get(old_hash)
        if candidates:
            new_sec = candidates.popleft()
            matched_old_keys.add(old_sec.section_key)
            matched_new_keys.add(new_sec.section_key)
            diffs.append(
                SectionDiffRecord(
                    diff_type="moved",
                    old_keys=[old_sec.section_key],
                    new_keys=[new_sec.section_key],
                    similarity_score=1.0,
                )
            )

    rem_old = [sec for sec in unmatched_old if sec.section_key not in matched_old_keys]
    rem_new = [sec for sec in unmatched_new if sec.section_key not in matched_new_keys]

    # 3. Embedding cosine similarity: split, merged, then renamed_modified
    embed_old = [sec for sec in rem_old if sec.section_key in embeddings]
    embed_new = [sec for sec in rem_new if sec.section_key in embeddings]

    if embed_old and embed_new:
        sim_matrix = _cosine_similarity_matrix(
            [embeddings[sec.section_key] for sec in embed_old],
            [embeddings[sec.section_key] for sec in embed_new],
        )
        used_old: set[int] = set()
        used_new: set[int] = set()

        # 3a. Splits: 1 old -> >=2 new where each new prefers that old (>= split_merge_threshold)
        new_groups_by_old: dict[int, list[int]] = defaultdict(list)
        for j in range(len(embed_new)):
            col = sim_matrix[:, j]
            best_i = int(np.argmax(col))
            if float(col[best_i]) >= split_merge_threshold:
                new_groups_by_old[best_i].append(j)

        for i in sorted(new_groups_by_old):
            group_j = new_groups_by_old[i]
            if len(group_j) >= 2:
                mean_sim = float(np.mean([sim_matrix[i, j] for j in group_j]))
                used_old.add(i)
                used_new.update(group_j)
                matched_old_keys.add(embed_old[i].section_key)
                matched_new_keys.update(embed_new[j].section_key for j in group_j)
                diffs.append(
                    SectionDiffRecord(
                        diff_type="split",
                        old_keys=[embed_old[i].section_key],
                        new_keys=[embed_new[j].section_key for j in group_j],
                        similarity_score=mean_sim,
                    )
                )

        # 3b. Merges: >=2 old -> 1 new where each old prefers that new (>= split_merge_threshold)
        avail_new = [j for j in range(len(embed_new)) if j not in used_new]
        if avail_new:
            old_groups_by_new: dict[int, list[int]] = defaultdict(list)
            for i in range(len(embed_old)):
                if i in used_old:
                    continue
                best_j = max(avail_new, key=lambda j, row=i: (float(sim_matrix[row, j]), -j))
                if float(sim_matrix[i, best_j]) >= split_merge_threshold:
                    old_groups_by_new[best_j].append(i)

            for j in sorted(old_groups_by_new):
                group_i = old_groups_by_new[j]
                if len(group_i) >= 2:
                    mean_sim = float(np.mean([sim_matrix[i, j] for i in group_i]))
                    used_new.add(j)
                    used_old.update(group_i)
                    matched_new_keys.add(embed_new[j].section_key)
                    matched_old_keys.update(embed_old[i].section_key for i in group_i)
                    diffs.append(
                        SectionDiffRecord(
                            diff_type="merged",
                            old_keys=[embed_old[i].section_key for i in group_i],
                            new_keys=[embed_new[j].section_key],
                            similarity_score=mean_sim,
                        )
                    )

        # 3c. Renamed + modified: greedy 1-to-1 (>= rename_threshold)
        candidates_1to1: list[tuple[float, int, int]] = []
        for i in range(len(embed_old)):
            if i in used_old:
                continue
            for j in range(len(embed_new)):
                if j in used_new:
                    continue
                score = float(sim_matrix[i, j])
                if score >= rename_threshold:
                    candidates_1to1.append((score, i, j))
        candidates_1to1.sort(key=lambda item: (-item[0], item[1], item[2]))
        for score, i, j in candidates_1to1:
            if i in used_old or j in used_new:
                continue
            used_old.add(i)
            used_new.add(j)
            matched_old_keys.add(embed_old[i].section_key)
            matched_new_keys.add(embed_new[j].section_key)
            diffs.append(
                SectionDiffRecord(
                    diff_type="renamed_modified",
                    old_keys=[embed_old[i].section_key],
                    new_keys=[embed_new[j].section_key],
                    similarity_score=score,
                )
            )

    # 4. Remaining unmatched sections are true removals / additions
    for old_sec in rem_old:
        if old_sec.section_key not in matched_old_keys:
            diffs.append(
                SectionDiffRecord(
                    diff_type="removed",
                    old_keys=[old_sec.section_key],
                    new_keys=[],
                    similarity_score=None,
                )
            )
    for new_sec in rem_new:
        if new_sec.section_key not in matched_new_keys:
            diffs.append(
                SectionDiffRecord(
                    diff_type="added",
                    old_keys=[],
                    new_keys=[new_sec.section_key],
                    similarity_score=None,
                )
            )

    return diffs
