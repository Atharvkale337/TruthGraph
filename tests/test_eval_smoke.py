from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from truthgraph.connectors.base import NormalizedSection
from truthgraph.ingestion.diff_engine import compute_section_diffs
from truthgraph.ml.embeddings import HashFakeEmbeddingProvider

REPO_ROOT = Path(__file__).resolve().parent.parent
REPLAY_PATH = REPO_ROOT / "evals" / "datasets" / "github_replay.json"
CLAIM_SUITE_PATH = REPO_ROOT / "evals" / "datasets" / "claim_corruption_suite.json"

EXPECTED_CATEGORIES = {
    "breaking_api",
    "deprecation_rename",
    "new_addition",
    "heading_move_split",
    "typo_noise",
    "historical",
}
EXPECTED_REPOS = {"pydantic/pydantic", "fastapi/fastapi"}
EXPECTED_IMPACTS = {"stale", "historically_valid", "unchanged"}
EXPECTED_INTENTS = {"current_state", "as_of_version", "historical"}
EXPECTED_BASELINES = {
    "plain_rag",
    "brute_force_llm",
    "citation_lineage_only",
    "truthgraph_full",
}
EXPECTED_CLAIM_SUBTYPES = {
    "true_paraphrase",
    "supported_code_claim",
    "hard_negative_wrong_version",
    "hard_negative_numeric_swap",
    "hard_negative_flag_swap",
    "hard_negative_partial_truth",
    "invented_symbol",
}


def _to_norm_sections(raw_sections: list[dict[str, str]]) -> list[NormalizedSection]:
    return [
        NormalizedSection(
            section_key=item["section_key"],
            title=item["title"],
            content=item["content"],
            url=item.get("url", ""),
        )
        for item in raw_sections
    ]


def test_github_replay_dataset_schema_and_stratification() -> None:
    assert REPLAY_PATH.exists(), f"Missing dataset: {REPLAY_PATH}"
    data = json.loads(REPLAY_PATH.read_text(encoding="utf-8"))
    assert "cases" in data
    cases = data["cases"]

    assert len(cases) == 60
    ids = [case["id"] for case in cases]
    assert len(set(ids)) == 60

    split_counts = Counter(case["split"] for case in cases)
    assert split_counts == {"dev": 20, "test": 40}

    smoke_cases = [case for case in cases if case["smoke"]]
    assert len(smoke_cases) >= 10
    assert {case["category"] for case in smoke_cases} == EXPECTED_CATEGORIES

    cat_counts = Counter(case["category"] for case in cases)
    assert set(cat_counts.keys()) == EXPECTED_CATEGORIES
    assert all(count == 10 for count in cat_counts.values())

    repo_counts = Counter(case["repo"] for case in cases)
    assert set(repo_counts.keys()) == EXPECTED_REPOS
    assert repo_counts["pydantic/pydantic"] == 30
    assert repo_counts["fastapi/fastapi"] == 30

    required_fields = {
        "id",
        "repo",
        "t0_version",
        "t1_version",
        "t0_published_at",
        "t1_published_at",
        "split",
        "smoke",
        "category",
        "question",
        "expected_temporal_intent",
        "expected_impact",
        "required_assertions",
        "forbidden_assertions",
        "t0_sections",
        "t1_sections",
        "t0_draft_answer",
    }
    for case in cases:
        missing = required_fields - set(case.keys())
        assert not missing, f"Case {case.get('id')} missing fields: {missing}"
        assert case["t0_version"] != case["t1_version"]
        assert case["expected_temporal_intent"] in EXPECTED_INTENTS
        assert case["expected_impact"] in EXPECTED_IMPACTS
        assert isinstance(case["smoke"], bool)
        assert isinstance(case["required_assertions"], list) and case["required_assertions"]
        assert isinstance(case["forbidden_assertions"], list)
        if case["expected_impact"] == "stale":
            assert case["forbidden_assertions"], f"Stale case {case['id']} needs forbidden checks"
        assert case["t0_sections"] and case["t1_sections"]
        draft = case["t0_draft_answer"]
        assert draft["answer_text"] and draft["claims"]


def test_github_replay_fixtures_match_diff_engine_contracts() -> None:
    data = json.loads(REPLAY_PATH.read_text(encoding="utf-8"))
    embedder = HashFakeEmbeddingProvider()

    for case in data["cases"]:
        t0 = _to_norm_sections(case["t0_sections"])
        t1 = _to_norm_sections(case["t1_sections"])
        emb_map: dict[str, list[float]] = {}
        t0_vecs = embedder.embed_texts([f"{s.title}\n\n{s.content}" for s in t0])
        for sec, vec in zip(t0, t0_vecs, strict=True):
            emb_map[sec.section_key] = vec
        t1_vecs = embedder.embed_texts([f"{s.title}\n\n{s.content}" for s in t1])
        for sec, vec in zip(t1, t1_vecs, strict=True):
            emb_map[sec.section_key] = vec

        diffs = compute_section_diffs(t0, t1, emb_map)
        diff_types = {d.diff_type for d in diffs}
        category = case["category"]

        if category == "typo_noise":
            assert diff_types == {"noise"}, (
                f"{case['id']} expected only noise diffs, got {diff_types}"
            )
        elif category == "heading_move_split":
            assert diff_types & {"moved", "split"}, (
                f"{case['id']} expected moved or split diff, got {diff_types}"
            )
            assert not (diff_types & {"modified", "removed", "added"}), (
                f"{case['id']} unexpected non-move/split diff: {diff_types}"
            )
        elif category == "new_addition":
            assert "added" in diff_types, f"{case['id']} expected added diff, got {diff_types}"
            assert not (diff_types & {"modified", "removed", "renamed_modified"}), (
                f"{case['id']} should test Path 2 without modifying cited t0 section: {diff_types}"
            )
        elif category in {"breaking_api", "deprecation_rename"}:
            assert diff_types & {"modified", "renamed_modified", "removed", "merged"}, (
                f"{case['id']} expected semantic Path-1 diff, got {diff_types}"
            )


def test_claim_corruption_suite_schema_and_balance() -> None:
    assert CLAIM_SUITE_PATH.exists(), f"Missing dataset: {CLAIM_SUITE_PATH}"
    data = json.loads(CLAIM_SUITE_PATH.read_text(encoding="utf-8"))
    assert "claims" in data
    claims = data["claims"]

    assert len(claims) == 100
    ids = [item["id"] for item in claims]
    assert len(set(ids)) == 100

    label_counts = Counter(item["expected_label"] for item in claims)
    assert label_counts == {"grounded": 50, "hallucinated": 50}

    subtypes = {item["subtype"] for item in claims}
    assert subtypes == EXPECTED_CLAIM_SUBTYPES

    for item in claims:
        assert item["claim_type"] in {"verifiable_fact", "code_assertion"}
        assert item["claim_text"].strip()
        assert isinstance(item["premise_sections"], list) and item["premise_sections"]
        for sec in item["premise_sections"]:
            assert {"section_key", "version_id", "title", "content"} <= set(sec.keys())


def test_bootstrap_and_oracle_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from evals.runner import bootstrap_prf_ci, grade_answer_oracle

    y_true = [True, True, True, True, False, False, False, False]
    y_pred = [True, True, True, False, False, False, False, True]
    ci_a = bootstrap_prf_ci(y_true, y_pred, n_resamples=1000, seed=42)
    ci_b = bootstrap_prf_ci(y_true, y_pred, n_resamples=1000, seed=42)
    assert ci_a == ci_b
    for metric in ("precision", "recall", "f1"):
        entry = ci_a[metric]
        assert 0.0 <= entry["ci_low"] <= entry["point"] <= entry["ci_high"] <= 1.0

    passed, details = grade_answer_oracle(
        "Use @field_validator with model_config = ConfigDict(from_attributes=True).",
        required_assertions=["@field_validator", r"re:ConfigDict\(from_attributes=True\)"],
        forbidden_assertions=["@validator", "orm_mode"],
    )
    assert passed is True
    assert details["missing_required"] == []
    assert details["matched_forbidden"] == []

    failed, fail_details = grade_answer_oracle(
        "Use @validator with orm_mode = True.",
        required_assertions=["@field_validator"],
        forbidden_assertions=["@validator"],
    )
    assert failed is False
    assert fail_details["missing_required"] == ["@field_validator"]
    assert fail_details["matched_forbidden"] == ["@validator"]


def test_eval_runner_smoke_mock_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "results"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "evals.runner",
            "--mode",
            "smoke",
            "--mock",
            "--output-dir",
            str(out_dir),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    latest_path = out_dir / "latest.json"
    scorecard_path = out_dir / "scorecard.md"
    assert latest_path.exists()
    assert scorecard_path.exists()

    report = json.loads(latest_path.read_text(encoding="utf-8"))
    assert report["mode"] == "smoke"
    assert report["mock"] is True
    assert report["bootstrap"]["n_resamples"] == 1000
    assert set(report["baselines"].keys()) == EXPECTED_BASELINES

    # Verify t0 claim suite metrics
    t0 = report["t0_claim_suite"]
    assert t0["total_claims"] == 100
    assert t0["grounded_count"] == 50
    assert t0["hallucinated_count"] == 50
    assert set(t0["subtype_breakdown"].keys()) == EXPECTED_CLAIM_SUBTYPES
    assert t0["f1"] >= 0.80
    assert t0["nli_latency_ms"]["calls"] > 0
    assert len(t0["end_to_end_false_premise_probes"]["results"]) >= 3

    # Verify every baseline schema, CIs, categories, costs, latency, RAM
    for name in EXPECTED_BASELINES:
        b = report["baselines"][name]
        det = b["t1_stale_detection"]
        for metric in ("precision", "recall", "f1"):
            ci = det["bootstrap_ci"][metric]
            assert 0.0 <= ci["ci_low"] <= ci["point"] <= ci["ci_high"] <= 1.0
        assert set(det["per_category"].keys()) == EXPECTED_CATEGORIES
        assert 0.0 <= det["noise_false_positive_rate_pct"] <= 100.0

        cost = b["cost_and_hardware"]
        assert cost["input_tokens"] >= 0
        assert cost["output_tokens"] >= 0
        assert cost["estimated_cost_usd"] >= 0.0
        assert "p50_ms" in cost["nli_latency_ms"]
        assert "p95_ms" in cost["nli_latency_ms"]
        assert cost["peak_ram_mb"] > 0.0

        repair = b["repair"]
        assert 0.0 <= repair["post_repair_correctness_pct"] <= 100.0
        assert "precision" in repair["needs_review_abstention"]

    # Architectural invariants separating the 4 baselines
    plain = report["baselines"]["plain_rag"]
    brute = report["baselines"]["brute_force_llm"]
    lineage = report["baselines"]["citation_lineage_only"]
    tg = report["baselines"]["truthgraph_full"]

    assert plain["t1_stale_detection"]["recall"] == 0.0
    assert tg["t1_stale_detection"]["noise_false_positive_rate_pct"] == 0.0
    assert lineage["t1_stale_detection"]["noise_false_positive_rate_pct"] > 0.0
    assert lineage["t1_stale_detection"]["per_category"]["new_addition"]["tp"] == 0
    assert tg["t1_stale_detection"]["per_category"]["new_addition"]["tp"] > 0
    assert tg["cost_and_hardware"]["t1_llm_calls"] < brute["cost_and_hardware"]["t1_llm_calls"]
    assert tg["cost_and_hardware"]["t1_estimated_cost_usd"] < (
        brute["cost_and_hardware"]["t1_estimated_cost_usd"]
    )
    assert tg["cost_and_hardware"]["nli_calls"] > 0
    assert tg["t1_stale_detection"]["f1"] > plain["t1_stale_detection"]["f1"]
    assert tg["t1_stale_detection"]["f1"] > lineage["t1_stale_detection"]["f1"]

    scorecard = scorecard_path.read_text(encoding="utf-8")
    for baseline_name in (
        "Plain RAG",
        "Brute-Force LLM",
        "Citation-Lineage Only",
        "TRUTHGRAPH Full",
    ):
        assert baseline_name in scorecard
    assert "gemini-2.5-flash" in scorecard
    assert "95% CI" in scorecard
    assert "p50" in scorecard and "p95" in scorecard and "RAM" in scorecard


def test_eval_runner_live_mode_fails_closed_without_credentials(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "evals.runner",
            "--mode",
            "smoke",
            "--output-dir",
            str(tmp_path / "live"),
        ],
        cwd=REPO_ROOT,
        env={"PATH": "", "GEMINI_API_KEY": "", "OPENAI_API_KEY": ""},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "mock" in (proc.stderr + proc.stdout).lower() or "key" in (
        proc.stderr + proc.stdout
    ).lower() or "ml" in (proc.stderr + proc.stdout).lower()
