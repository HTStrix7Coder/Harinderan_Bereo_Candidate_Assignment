"""Tests for structured filtering, time-range ambiguity handling, and grounding guards."""

from datetime import date
from pathlib import Path

from llama_index.core import VectorStoreIndex
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import MockLLM

from app.ingest import load_suppliers_csv, record_to_text_node
from app.retrieval import ProcurementRAGService, analyze_and_filter_records

CSV_PATH = Path(__file__).resolve().parent.parent / "suppliers.csv"


def _build_test_service(ref_date: date = date(2026, 12, 16)) -> ProcurementRAGService:
    records = load_suppliers_csv(CSV_PATH)
    nodes = [record_to_text_node(r) for r in records]
    embed_model = MockEmbedding(embed_dim=8)
    index = VectorStoreIndex(nodes=nodes, embed_model=embed_model)
    llm = MockLLM(max_tokens=256)
    return ProcurementRAGService(
        records=records,
        index=index,
        llm=llm,
        similarity_top_k=5,
        min_similarity_score=0.0,
        reference_date=ref_date,
    )


def test_structured_apac_risk_above_7() -> None:
    records = load_suppliers_csv(CSV_PATH)
    res = analyze_and_filter_records(
        "Which suppliers in APAC have a risk score above 7?",
        records,
        ref_date=date(2026, 12, 16),
    )
    assert res.is_structured is True
    names = {r.supplier_name for r in res.matched_records}
    assert names == {
        "Northwind Components",
        "Rinko Electronics",
        "Orion Semiconductors",
        "Tatsu Robotics",
        "Atlas Circuit Boards",
        "Vanguard Microchips",
    }


def test_structured_top_3_electronics_by_price() -> None:
    records = load_suppliers_csv(CSV_PATH)
    res = analyze_and_filter_records(
        "Compare pricing trends between the top 3 suppliers in the Electronics category.",
        records,
        ref_date=date(2026, 12, 16),
    )
    assert res.is_structured is True
    assert len(res.matched_records) == 3
    assert [r.supplier_name for r in res.matched_records] == [
        "Vanguard Microchips",  # 128.9
        "Tatsu Robotics",       # 125.0
        "Atlas Circuit Boards", # 122.4
    ]


def test_time_range_next_6_months_reports_missing_dates() -> None:
    service = _build_test_service(ref_date=date(2026, 12, 16))
    resp = service.ask("Summarize the suppliers whose contracts expire in the next 6 months.")
    assert resp.grounded is True
    assert resp.coverage is not None
    assert resp.coverage.is_fully_covered is True
    assert "Blue Harbor Textiles" in resp.coverage.missing_date_suppliers
    assert "Crescent Energy Parts" in resp.coverage.missing_date_suppliers
    assert len(resp.citations) > 0
    for c in resp.citations:
        assert c.contract_end_date is not None
        assert "2026-12-16" <= c.contract_end_date <= "2027-06-16"


def test_ambiguous_time_range_beyond_dataset_coverage() -> None:
    service = _build_test_service(ref_date=date(2026, 12, 16))
    resp = service.ask("Which suppliers have contracts expiring in the next 5 years?")
    assert resp.coverage is not None
    assert resp.coverage.is_fully_covered is False
    assert resp.coverage.coverage_warning is not None
    assert "2028-04-04" in resp.coverage.coverage_warning


def test_time_range_completely_outside_dataset_triggers_guard() -> None:
    service = _build_test_service(ref_date=date(2026, 12, 16))
    resp = service.ask("Which contracts expire in 2030?")
    assert resp.grounded is False
    assert resp.citations == []
    assert resp.coverage is not None
    assert resp.coverage.is_fully_covered is False


def test_out_of_domain_question_triggers_guard() -> None:
    service = _build_test_service()
    resp = service.ask("What is the weather forecast for Tokyo tomorrow?")
    assert resp.grounded is False
    assert resp.retrieval_mode == "out_of_scope"
    assert resp.citations == []
    assert "cannot answer" in resp.answer.lower()
