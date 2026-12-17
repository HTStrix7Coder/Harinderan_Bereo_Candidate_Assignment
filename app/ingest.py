"""CSV ingestion, normalization, and LlamaIndex VectorStoreIndex management."""

from __future__ import annotations

import csv
import hashlib
from datetime import date
from pathlib import Path
from typing import Optional

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.schema import TextNode

from app.models import SupplierRecord


def _parse_date(raw: Optional[str]) -> Optional[date]:
    """Parse an ISO YYYY-MM-DD date string, returning None if blank."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return None
    return date.fromisoformat(cleaned)


def load_suppliers_csv(csv_path: Path) -> list[SupplierRecord]:
    """Load and normalize supplier records from CSV.

    Handles trailing empty columns (e.g., extra trailing commas in notes)
    and blank contract_end_date values.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Supplier dataset not found at {csv_path}")

    records: list[SupplierRecord] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            # Ignore extra trailing comma columns stored under key None
            supplier_name = (row.get("supplier_name") or "").strip()
            if not supplier_name:
                continue

            records.append(
                SupplierRecord(
                    row_id=idx,
                    csv_line=idx + 1,  # header is line 1
                    supplier_name=supplier_name,
                    category=(row.get("category") or "").strip(),
                    region=(row.get("region") or "").strip(),
                    risk_score=float((row.get("risk_score") or "0").strip()),
                    price_index=float((row.get("price_index") or "0").strip()),
                    contract_end_date=_parse_date(row.get("contract_end_date")),
                    notes=(row.get("notes") or "").strip().rstrip(","),
                )
            )
    return records


def record_to_text_node(record: SupplierRecord) -> TextNode:
    """Convert a SupplierRecord into a LlamaIndex TextNode with rich metadata."""
    contract_str = record.contract_end_date.isoformat() if record.contract_end_date else "Not finalized / missing"
    text = (
        f"Supplier: {record.supplier_name}\n"
        f"Row ID: {record.row_id} (CSV line {record.csv_line})\n"
        f"Category: {record.category}\n"
        f"Region: {record.region}\n"
        f"Risk Score: {record.risk_score}\n"
        f"Price Index: {record.price_index}\n"
        f"Contract End Date: {contract_str}\n"
        f"Notes: {record.notes}"
    )
    metadata = {
        "row_id": record.row_id,
        "csv_line": record.csv_line,
        "supplier_name": record.supplier_name,
        "category": record.category,
        "region": record.region,
        "risk_score": record.risk_score,
        "price_index": record.price_index,
        "contract_end_date": record.contract_end_date.isoformat() if record.contract_end_date else "",
        "has_contract_end_date": record.has_contract_end_date,
        "notes": record.notes,
    }
    return TextNode(
        id_=f"supplier-{record.row_id}",
        text=text,
        metadata=metadata,
        excluded_embed_metadata_keys=["csv_line", "has_contract_end_date"],
        excluded_llm_metadata_keys=["has_contract_end_date"],
    )


def _compute_csv_hash(csv_path: Path) -> str:
    """Return SHA-256 hex digest of the CSV file to detect data changes."""
    return hashlib.sha256(csv_path.read_bytes()).hexdigest()


def build_or_load_index(
    csv_path: Path,
    storage_dir: Path,
    embed_model: BaseEmbedding,
    force_rebuild: bool = False,
) -> tuple[list[SupplierRecord], VectorStoreIndex]:
    """Load supplier records and return a persisted or freshly built VectorStoreIndex.

    Rebuilds automatically when the CSV file hash changes or storage_dir is empty.
    """
    records = load_suppliers_csv(csv_path)
    csv_hash = _compute_csv_hash(csv_path)
    hash_file = storage_dir / ".csv_sha256"

    can_load = (
        not force_rebuild
        and storage_dir.exists()
        and hash_file.exists()
        and hash_file.read_text(encoding="utf-8").strip() == csv_hash
    )

    if can_load:
        storage_context = StorageContext.from_defaults(persist_dir=str(storage_context_path(storage_dir)))
        index = load_index_from_storage(storage_context, embed_model=embed_model)
        return records, index

    nodes = [record_to_text_node(r) for r in records]
    index = VectorStoreIndex(nodes=nodes, embed_model=embed_model)
    storage_dir.mkdir(parents=True, exist_ok=True)
    index.storage_context.persist(persist_dir=str(storage_dir))
    hash_file.write_text(csv_hash, encoding="utf-8")
    return records, index


def storage_context_path(storage_dir: Path) -> Path:
    """Return the directory path used for LlamaIndex storage persistence."""
    return storage_dir
