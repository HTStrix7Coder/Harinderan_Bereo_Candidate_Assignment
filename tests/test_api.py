"""FastAPI endpoint tests using TestClient with mocked LlamaIndex components."""

from datetime import date
from pathlib import Path

from fastapi.testclient import TestClient
from llama_index.core import VectorStoreIndex
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import MockLLM

from app.ingest import load_suppliers_csv, record_to_text_node
from app.main import app
from app.retrieval import ProcurementRAGService

CSV_PATH = Path(__file__).resolve().parent.parent / "suppliers.csv"


def _attach_mock_service() -> None:
    records = load_suppliers_csv(CSV_PATH)
    nodes = [record_to_text_node(r) for r in records]
    index = VectorStoreIndex(nodes=nodes, embed_model=MockEmbedding(embed_dim=8))
    app.state.records = records
    app.state.rag_service = ProcurementRAGService(
        records=records,
        index=index,
        llm=MockLLM(max_tokens=256),
        similarity_top_k=5,
        min_similarity_score=0.0,
        reference_date=date(2026, 12, 16),
    )


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        _attach_mock_service()
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["record_count"] == 41
        assert data["dataset_date_range"]["min_date"] == "2026-02-14"
        assert data["dataset_date_range"]["max_date"] == "2028-04-04"


def test_ask_endpoint_grounded_response() -> None:
    with TestClient(app) as client:
        _attach_mock_service()
        resp = client.post(
            "/ask",
            json={"question": "Which suppliers in APAC have a risk score above 7?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["grounded"] is True
        assert len(data["citations"]) == 6
        assert any(c["supplier_name"] == "Vanguard Microchips" for c in data["citations"])


def test_ask_endpoint_out_of_scope() -> None:
    with TestClient(app) as client:
        _attach_mock_service()
        resp = client.post(
            "/ask",
            json={"question": "Who won the World Cup in 2022?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["grounded"] is False
        assert data["retrieval_mode"] == "out_of_scope"
        assert data["citations"] == []
