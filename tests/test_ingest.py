"""Tests for CSV ingestion, normalization, and LlamaIndex VectorStoreIndex persistence."""

from pathlib import Path

from llama_index.core.embeddings import MockEmbedding

from app.ingest import build_or_load_index, load_suppliers_csv, record_to_text_node

CSV_PATH = Path(__file__).resolve().parent.parent / "suppliers.csv"


def test_load_suppliers_csv_parses_all_rows() -> None:
    records = load_suppliers_csv(CSV_PATH)
    assert len(records) == 41

    # Row 1: Northwind Components
    first = records[0]
    assert first.row_id == 1
    assert first.csv_line == 2
    assert first.supplier_name == "Northwind Components"
    assert first.region == "APAC"
    assert first.risk_score == 8.2

    # Row 6: Blue Harbor Textiles (missing contract_end_date)
    blue_harbor = next(r for r in records if r.supplier_name == "Blue Harbor Textiles")
    assert blue_harbor.contract_end_date is None
    assert blue_harbor.has_contract_end_date is False

    # Row 18: Crescent Energy Parts (missing contract_end_date)
    crescent = next(r for r in records if r.supplier_name == "Crescent Energy Parts")
    assert crescent.contract_end_date is None

    # Row 32: Sapphire Dye Works (trailing comma in CSV stripped cleanly)
    sapphire = next(r for r in records if r.supplier_name == "Sapphire Dye Works")
    assert sapphire.notes == "No contract end date on file"


def test_record_to_text_node_metadata() -> None:
    records = load_suppliers_csv(CSV_PATH)
    node = record_to_text_node(records[0])
    assert node.id_ == "supplier-1"
    assert node.metadata["supplier_name"] == "Northwind Components"
    assert node.metadata["risk_score"] == 8.2
    assert "Northwind Components" in node.text


def test_build_and_reload_index(tmp_path: Path) -> None:
    embed_model = MockEmbedding(embed_dim=8)
    storage_dir = tmp_path / "storage"

    records_1, index_1 = build_or_load_index(CSV_PATH, storage_dir, embed_model=embed_model)
    assert len(records_1) == 41
    assert (storage_dir / ".csv_sha256").exists()
    assert index_1 is not None

    # Second call loads from persisted storage without rebuilding
    records_2, index_2 = build_or_load_index(CSV_PATH, storage_dir, embed_model=embed_model)
    assert len(records_2) == 41
    assert index_2 is not None
