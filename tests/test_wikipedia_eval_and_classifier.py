from __future__ import annotations

import json
import subprocess
import sys
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session

from truthgraph.connectors.base import NormalizedSection
from truthgraph.db.models import (
    EMBEDDING_DIM,
    Answer,
    CandidateRepair,
    Claim,
    ClaimEvidence,
    InvalidationEvent,
    Section,
    SectionDiff,
    Snapshot,
    Source,
)
from truthgraph.db.session import Base
from truthgraph.domain.state_machine import AnswerStatus
from truthgraph.impact.engine import (
    ChangeClassificationVerdict,
    run_impact_for_snapshot,
)
from truthgraph.ingestion.diff_engine import compute_section_diffs
from truthgraph.ingestion.service import _build_tsv_value
from truthgraph.llm.client import FakeLLMClient, LLMError
from truthgraph.ml.embeddings import HashFakeEmbeddingProvider
from truthgraph.ml.nli import MockNLIVerifier, NLIScores
from truthgraph.verification.prompts import DecomposedClaim, DraftAnswerPayload

REPO_ROOT = Path(__file__).resolve().parent.parent
WIKI_REPLAY_PATH = REPO_ROOT / "evals" / "datasets" / "wikipedia_replay.json"

EXPECTED_WIKI_CATEGORIES = {
    "leadership_evolution",
    "metric_update",
    "retroactive_correction",
    "new_addition",
    "typo_noise",
    "historical",
}
EXPECTED_GOLD_CLASSIFICATIONS = {"evolution", "correction", "noise"}


def _make_sqlite_engine():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_conn: Any, _connection_record: Any) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    return engine


def _seed_snapshot_pair(
    session: Session,
    embedder: HashFakeEmbeddingProvider,
    *,
    t0_title: str,
    t0_content: str,
    t1_title: str,
    t1_content: str,
    change_classification: str | None = "unknown",
    t0_version: str = "1192001401",
    t1_version: str = "1195001402",
) -> tuple[Source, Snapshot, Section, Snapshot, Section, SectionDiff]:
    now = datetime.now(UTC)
    source = Source(
        connector_type="wikipedia",
        external_key=f"wiki::{uuid.uuid4().hex[:8]}",
        display_name="Nvidia",
    )
    session.add(source)
    session.flush()

    v1 = Snapshot(
        source_id=source.id,
        version_id=t0_version,
        parent_snapshot_id=None,
        published_at=now,
        ingested_at=now,
        impact_status="completed",
    )
    session.add(v1)
    session.flush()

    sec_v1 = Section(
        snapshot_id=v1.id,
        source_id=source.id,
        section_key="nvidia#facts",
        title=t0_title,
        content=t0_content,
        content_hash=uuid.uuid4().hex + uuid.uuid4().hex,
        tsv=_build_tsv_value("sqlite", t0_title, t0_content),
        embedding=embedder.embed_texts([f"{t0_title}\n\n{t0_content}"])[0],
        entities=["Nvidia"],
        valid_from=now,
        valid_until=now,
        is_current=False,
    )
    session.add(sec_v1)
    session.flush()

    v2 = Snapshot(
        source_id=source.id,
        version_id=t1_version,
        parent_snapshot_id=v1.id,
        published_at=now,
        ingested_at=now,
        impact_status="pending",
    )
    session.add(v2)
    session.flush()

    sec_v2 = Section(
        snapshot_id=v2.id,
        source_id=source.id,
        section_key="nvidia#facts",
        title=t1_title,
        content=t1_content,
        content_hash=uuid.uuid4().hex + uuid.uuid4().hex,
        tsv=_build_tsv_value("sqlite", t1_title, t1_content),
        embedding=embedder.embed_texts([f"{t1_title}\n\n{t1_content}"])[0],
        entities=["Nvidia"],
        valid_from=now,
        valid_until=None,
        is_current=True,
    )
    session.add(sec_v2)
    session.flush()

    diff = SectionDiff(
        source_id=source.id,
        from_snapshot_id=v1.id,
        to_snapshot_id=v2.id,
        diff_type="modified",
        old_section_ids=[sec_v1.id],
        new_section_ids=[sec_v2.id],
        change_classification=change_classification,
    )
    session.add(diff)
    session.flush()
    return source, v1, sec_v1, v2, sec_v2, diff


def _add_answer(
    session: Session,
    embedder: HashFakeEmbeddingProvider,
    sec: Section,
    *,
    question: str,
    answer_text: str,
    claim_text: str,
    temporal_intent: str,
    as_of_version_id: str | None = None,
) -> Answer:
    ans = Answer(
        artifact_type="qa",
        question=question,
        temporal_intent=temporal_intent,
        as_of_version_id=as_of_version_id,
        answer_text=answer_text,
        status=AnswerStatus.VERIFIED.value,
        is_auto_repaired=False,
    )
    session.add(ans)
    session.flush()
    claim = Claim(
        answer_id=ans.id,
        claim_index=0,
        claim_type="verifiable_fact",
        claim_text=claim_text,
        embedding=embedder.embed_texts([claim_text])[0],
        entities=["Nvidia"],
        verification_status="supported",
        nli_score=0.92,
        verifier_model="mock-nli",
        thresholds_version="v1:s=0.75,c=0.70,u=0.45",
    )
    session.add(claim)
    session.flush()
    session.add(
        ClaimEvidence(
            claim_id=claim.id,
            section_id=sec.id,
            section_key=sec.section_key,
            source_id=sec.source_id,
            relation="verified_support",
            nli_label="entailment",
            nli_score=0.92,
            verifier_model="mock-nli",
        )
    )
    session.flush()
    return ans


def test_lazy_classifier_not_called_for_current_state_answer() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        _src, _v1, sec_v1, v2, _sec_v2, diff = _seed_snapshot_pair(
            session,
            embedder,
            t0_title="Financials",
            t0_content="Nvidia reported annual revenue of $60.9 billion for fiscal 2024.",
            t1_title="Financials",
            t1_content="Nvidia reported annual revenue of $130.5 billion for fiscal 2025.",
            change_classification="unknown",
        )
        ans = _add_answer(
            session,
            embedder,
            sec_v1,
            question="What is Nvidia's latest annual revenue?",
            answer_text="Nvidia reported annual revenue of $60.9 billion for fiscal 2024.",
            claim_text="Nvidia reported annual revenue of $60.9 billion for fiscal 2024.",
            temporal_intent="current_state",
        )
        session.commit()

        schemas_seen: list[str] = []

        def handler(_sys: str, _usr: str, schema: type[BaseModel]) -> BaseModel:
            schemas_seen.append(schema.__name__)
            if schema is DraftAnswerPayload:
                return DraftAnswerPayload(
                    answer_text="Nvidia reported annual revenue of $130.5 billion for fiscal 2025.",
                    temporal_intent="current_state",
                    claims=[
                        DecomposedClaim(
                            claim_text=(
                                "Nvidia reported annual revenue of $130.5 billion for fiscal 2025."
                            ),
                            claim_type="verifiable_fact",
                            entities=["Nvidia"],
                        )
                    ],
                )
            raise AssertionError(f"Unexpected schema invoked: {schema.__name__}")

        summary = run_impact_for_snapshot(
            session, v2.id, FakeLLMClient(handler=handler), embedder, MockNLIVerifier()
        )
        assert schemas_seen == ["DraftAnswerPayload"]
        assert "ChangeClassificationVerdict" not in schemas_seen
        assert summary.auto_repaired == 1
        assert summary.llm_calls == 1

        session.refresh(ans)
        session.refresh(diff)
        assert ans.status == AnswerStatus.SUPERSEDED.value
        assert diff.change_classification == "unknown"


def test_lazy_classifier_evolution_caches_and_protects_historical_answers() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        _src, _v1, sec_v1, v2, _sec_v2, diff = _seed_snapshot_pair(
            session,
            embedder,
            t0_title="Financials </old_section>",
            t0_content="Nvidia reported revenue of $60.9 billion for fiscal 2024.",
            t1_title="Financials </new_section>",
            t1_content="Nvidia reported revenue of $130.5 billion for fiscal 2025.",
            change_classification="unknown",
        )
        ans_hist = _add_answer(
            session,
            embedder,
            sec_v1,
            question="In fiscal 2024, what was Nvidia's revenue?",
            answer_text="In fiscal 2024, Nvidia reported revenue of $60.9 billion.",
            claim_text="Nvidia reported revenue of $60.9 billion for fiscal 2024.",
            temporal_intent="historical",
        )
        ans_as_of = _add_answer(
            session,
            embedder,
            sec_v1,
            question="As of revision 1192001401, what was Nvidia's revenue?",
            answer_text="As of revision 1192001401, Nvidia reported revenue of $60.9 billion.",
            claim_text="Nvidia reported revenue of $60.9 billion for fiscal 2024.",
            temporal_intent="as_of_version",
            as_of_version_id="1192001401",
        )
        session.commit()

        llm = FakeLLMClient(
            [
                ChangeClassificationVerdict(
                    classification="evolution",
                    reason=(
                        "Later fiscal year revenue replaced earlier year; FY2024 remained valid."
                    ),
                )
            ]
        )
        verifier = MockNLIVerifier(
            default_scores=NLIScores(entailment=0.05, neutral=0.10, contradiction=0.85)
        )
        summary = run_impact_for_snapshot(session, v2.id, llm, embedder, verifier)

        assert summary.candidates_checked == 2
        assert summary.skipped_valid == 2
        assert summary.auto_repaired == 0
        assert summary.needs_review == 0
        assert summary.llm_calls == 1
        assert summary.nli_calls == 0

        cls_user_prompt = llm.calls[0][1]
        assert cls_user_prompt.count("</old_section>") == 1
        assert cls_user_prompt.count("</new_section>") == 1
        assert "&lt;/old_section>" in cls_user_prompt
        assert "&lt;/new_section>" in cls_user_prompt

        session.refresh(diff)
        session.refresh(ans_hist)
        session.refresh(ans_as_of)
        assert diff.change_classification == "evolution"
        assert ans_hist.status == AnswerStatus.VERIFIED.value
        assert ans_as_of.status == AnswerStatus.VERIFIED.value


def test_lazy_classifier_correction_caches_invalidates_and_repairs_as_of_version() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        _src, _v1, sec_v1, v2, sec_v2, diff = _seed_snapshot_pair(
            session,
            embedder,
            t0_title="Employees",
            t0_content="Nvidia employed 26,196 full-time staff at the end of fiscal 2024.",
            t1_title="Employees",
            t1_content=(
                "Correction: Nvidia employed 29,600 full-time staff at the end of fiscal 2024."
            ),
            change_classification="unknown",
        )
        old_ans = _add_answer(
            session,
            embedder,
            sec_v1,
            question="As of revision 1192001401, how many employees did Nvidia have in FY2024?",
            answer_text="Nvidia employed 26,196 full-time staff at the end of fiscal 2024.",
            claim_text="Nvidia employed 26,196 full-time staff at the end of fiscal 2024.",
            temporal_intent="as_of_version",
            as_of_version_id="1192001401",
        )
        session.commit()

        llm = FakeLLMClient(
            [
                ChangeClassificationVerdict(
                    classification="correction",
                    reason="Restated headcount corrects an erroneous FY2024 figure.",
                ),
                DraftAnswerPayload(
                    answer_text="Nvidia employed 29,600 full-time staff at the end of fiscal 2024.",
                    temporal_intent="current_state",
                    as_of_version_id=None,
                    claims=[
                        DecomposedClaim(
                            claim_text=(
                                "Nvidia employed 29,600 full-time staff at the end of fiscal 2024."
                            ),
                            claim_type="verifiable_fact",
                            entities=["Nvidia", "29,600"],
                        )
                    ],
                ),
            ]
        )

        def scorer(premise: str, hypothesis: str) -> NLIScores:
            if "29,600" in premise and "29,600" in hypothesis:
                return NLIScores(entailment=0.95, neutral=0.03, contradiction=0.02)
            return NLIScores(entailment=0.05, neutral=0.10, contradiction=0.85)

        summary = run_impact_for_snapshot(session, v2.id, llm, embedder, MockNLIVerifier(scorer))
        assert summary.candidates_checked == 1
        assert summary.auto_repaired == 1
        assert summary.llm_calls == 2

        session.refresh(diff)
        session.refresh(old_ans)
        assert diff.change_classification == "correction"
        assert old_ans.status == AnswerStatus.SUPERSEDED.value

        repaired = session.scalars(
            select(Answer).where(Answer.parent_answer_id == old_ans.id)
        ).one()
        assert repaired.status == AnswerStatus.VERIFIED.value
        assert repaired.temporal_intent == "as_of_version"
        assert repaired.as_of_version_id == "1192001401"
        assert "29,600" in repaired.answer_text

        ev = session.scalars(
            select(ClaimEvidence)
            .join(Claim, Claim.id == ClaimEvidence.claim_id)
            .where(Claim.answer_id == repaired.id)
        ).one()
        assert ev.section_id == sec_v2.id


def test_lazy_classifier_llm_error_fails_closed_to_needs_review() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        _src, _v1, sec_v1, v2, _sec_v2, diff = _seed_snapshot_pair(
            session,
            embedder,
            t0_title="FY2022 Net Sales",
            t0_content="Apple reported FY2022 total net sales of $399.3 billion.",
            t1_title="FY2022 Net Sales",
            t1_content="Correction: Apple FY2022 total net sales were $394.3 billion.",
            change_classification="unknown",
        )
        ans = _add_answer(
            session,
            embedder,
            sec_v1,
            question="In FY2022, what were Apple's total net sales?",
            answer_text="Apple reported FY2022 total net sales of $399.3 billion.",
            claim_text="Apple reported FY2022 total net sales of $399.3 billion.",
            temporal_intent="historical",
        )
        session.commit()

        llm = FakeLLMClient([LLMError("classifier rate limited")])
        summary = run_impact_for_snapshot(session, v2.id, llm, embedder, MockNLIVerifier())
        assert summary.candidates_checked == 1
        assert summary.needs_review == 1
        assert summary.skipped_valid == 0
        assert summary.llm_calls == 1
        assert summary.nli_calls == 0

        session.refresh(ans)
        session.refresh(diff)
        assert ans.status == AnswerStatus.NEEDS_REVIEW.value
        assert diff.change_classification == "unknown"

        cand = session.scalars(
            select(CandidateRepair).where(CandidateRepair.answer_id == ans.id)
        ).one()
        assert cand.snapshot_id == v2.id
        assert "LLMError" in cand.failure_reason

        ev = session.scalars(
            select(InvalidationEvent).where(InvalidationEvent.answer_id == ans.id)
        ).one()
        assert ev.trigger_type == "classification_error"


def test_wikipedia_replay_dataset_schema_and_diff_contracts() -> None:
    assert WIKI_REPLAY_PATH.exists(), f"Missing dataset: {WIKI_REPLAY_PATH}"
    data = json.loads(WIKI_REPLAY_PATH.read_text(encoding="utf-8"))
    assert data["connector_type"] == "wikipedia"
    assert data["license"] == "CC BY-SA 4.0"
    assert "CC BY-SA 4.0" in data["attribution"]

    cases = data["cases"]
    assert len(cases) == 35
    assert len({case["id"] for case in cases}) == 35
    assert Counter(case["split"] for case in cases) == {"dev": 10, "test": 25}

    smoke_cases = [case for case in cases if case["smoke"]]
    assert len(smoke_cases) >= 6
    assert {case["category"] for case in smoke_cases} == EXPECTED_WIKI_CATEGORIES

    assert set(case["category"] for case in cases) == EXPECTED_WIKI_CATEGORIES
    entities = {case["entity"] for case in cases}
    assert 12 <= len(entities) <= 15

    required_fields = {
        "id",
        "connector_type",
        "license",
        "attribution",
        "repo",
        "entity",
        "page_title",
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
        "gold_change_classification",
        "required_assertions",
        "forbidden_assertions",
        "t0_sections",
        "t1_sections",
        "t0_draft_answer",
        "t1_repair_answer",
    }
    embedder = HashFakeEmbeddingProvider()
    for case in cases:
        missing = required_fields - set(case.keys())
        assert not missing, f"Case {case.get('id')} missing fields: {missing}"
        assert case["connector_type"] == "wikipedia"
        assert case["license"] == "CC BY-SA 4.0"
        assert case["gold_change_classification"] in EXPECTED_GOLD_CLASSIFICATIONS
        assert case["t0_version"] != case["t1_version"]
        assert case["required_assertions"]
        if case["expected_impact"] == "stale":
            assert case["forbidden_assertions"]
            assert case["t1_repair_answer"] is not None

        t0 = [
            NormalizedSection(s["section_key"], s["title"], s["content"], s.get("url", ""))
            for s in case["t0_sections"]
        ]
        t1 = [
            NormalizedSection(s["section_key"], s["title"], s["content"], s.get("url", ""))
            for s in case["t1_sections"]
        ]
        emb_map: dict[str, list[float]] = {}
        for sec, vec in zip(
            t0, embedder.embed_texts([f"{s.title}\n\n{s.content}" for s in t0]), strict=True
        ):
            emb_map[sec.section_key] = vec
        for sec, vec in zip(
            t1, embedder.embed_texts([f"{s.title}\n\n{s.content}" for s in t1]), strict=True
        ):
            emb_map[sec.section_key] = vec
        diff_types = {d.diff_type for d in compute_section_diffs(t0, t1, emb_map)}

        category = case["category"]
        if category == "typo_noise":
            assert diff_types == {"noise"}, f"{case['id']}: {diff_types}"
        elif category == "new_addition":
            assert "added" in diff_types, f"{case['id']}: {diff_types}"
            assert not (diff_types & {"modified", "removed", "renamed_modified"})
        else:
            assert diff_types & {"modified", "renamed_modified", "removed", "merged"}


def test_wikipedia_replay_oracle_self_consistency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from evals.runner import grade_answer_oracle

    cases = json.loads(WIKI_REPLAY_PATH.read_text(encoding="utf-8"))["cases"]
    assert len(cases) == 35
    for case in cases:
        t0_ok, t0_det = grade_answer_oracle(
            case["t0_draft_answer"]["answer_text"],
            case["required_assertions"],
            case["forbidden_assertions"],
        )
        if case["expected_impact"] == "stale":
            assert not t0_ok, f"Stale case {case['id']} t0 draft unexpectedly passed oracle"
            rep_ok, rep_det = grade_answer_oracle(
                case["t1_repair_answer"]["answer_text"],
                case["required_assertions"],
                case["forbidden_assertions"],
            )
            assert rep_ok, f"Repair for {case['id']} failed oracle: {rep_det}"
        else:
            assert t0_ok, f"Non-stale case {case['id']} t0 draft failed oracle: {t0_det}"


def test_eval_runner_dataset_all_smoke_mock_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "results_all"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "evals.runner",
            "--dataset",
            "all",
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
    assert report["dataset"] == "all"
    assert report["dataset_summary"]["replay_cases_total"] == 95
    assert set(report["dataset_breakdown"].keys()) == {"github", "wikipedia"}

    cls_eval = report["change_classifier_eval"]
    assert cls_eval["total"] >= 4
    assert cls_eval["accuracy"] == 1.0
    assert cls_eval["precision"] == 1.0
    assert cls_eval["recall"] == 1.0
    assert cls_eval["f1"] == 1.0
    assert cls_eval["current_state_classifier_calls"] == 0
    assert cls_eval["historical_classifier_calls"] >= 4

    tg = report["baselines"]["truthgraph_full"]
    assert tg["t1_stale_detection"]["noise_false_positive_rate_pct"] == 0.0
    assert report["dataset_breakdown"]["wikipedia"]["truthgraph_full"]["t1_stale_detection"][
        "per_category"
    ]["retroactive_correction"]["tp"] == 2
    assert report["dataset_breakdown"]["wikipedia"]["citation_lineage_only"]["t1_stale_detection"][
        "per_category"
    ]["retroactive_correction"]["tp"] == 0

    scorecard = scorecard_path.read_text(encoding="utf-8")
    assert "Per-Dataset Breakdown" in scorecard
    assert "Change Classifier Evaluation" in scorecard
    assert "`github`" in scorecard
    assert "`wikipedia`" in scorecard
    assert "Plain RAG" in scorecard
    assert "TRUTHGRAPH Full" in scorecard


def test_eval_runner_dataset_wikipedia_full_mock(tmp_path: Path) -> None:
    out_dir = tmp_path / "results_wiki_full"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "evals.runner",
            "--dataset",
            "wikipedia",
            "--mode",
            "full",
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

    report = json.loads((out_dir / "latest.json").read_text(encoding="utf-8"))
    assert report["dataset"] == "wikipedia"
    assert report["dataset_summary"]["replay_cases_total"] == 35
    assert report["dataset_summary"]["replay_cases_evaluated"] == 35

    cls_eval = report["change_classifier_eval"]
    assert cls_eval["total"] == 12
    assert cls_eval["tp"] == 6
    assert cls_eval["tn"] == 6
    assert cls_eval["fp"] == 0
    assert cls_eval["fn"] == 0
    assert cls_eval["accuracy"] == 1.0
    assert cls_eval["precision"] == 1.0
    assert cls_eval["recall"] == 1.0
    assert cls_eval["f1"] == 1.0
    assert cls_eval["historical_classifier_calls"] == 12
    assert cls_eval["current_state_classifier_calls"] == 0

    tg_det = report["baselines"]["truthgraph_full"]["t1_stale_detection"]
    lineage_det = report["baselines"]["citation_lineage_only"]["t1_stale_detection"]
    assert tg_det["noise_false_positive_rate_pct"] == 0.0
    assert tg_det["per_category"]["retroactive_correction"]["tp"] == 6
    assert tg_det["per_category"]["historical"]["fp"] == 0
    assert tg_det["per_category"]["new_addition"]["tp"] == 6
    assert lineage_det["per_category"]["retroactive_correction"]["tp"] == 0
