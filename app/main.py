"""FastAPI entrypoint for the Procurement Insight Assistant."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException

from app.config import Settings, get_settings
from app.ingest import build_or_load_index, load_suppliers_csv
from app.models import AskRequest, AskResponse, HealthResponse
from app.retrieval import ProcurementRAGService, get_dataset_date_bounds


def _create_rag_service(settings: Settings, force_rebuild: bool = False) -> Optional[ProcurementRAGService]:
    """Initialize LlamaIndex Gemini LLM, Gemini Embeddings, and VectorStoreIndex."""
    if not settings.google_api_key:
        return None

    from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
    from llama_index.llms.google_genai import GoogleGenAI

    embed_model = GoogleGenAIEmbedding(
        model_name=settings.gemini_embed_model,
        api_key=settings.google_api_key,
    )
    llm = GoogleGenAI(
        model=settings.gemini_model,
        api_key=settings.google_api_key,
    )
    records, index = build_or_load_index(
        csv_path=settings.csv_path,
        storage_dir=settings.storage_dir,
        embed_model=embed_model,
        force_rebuild=force_rebuild,
    )
    return ProcurementRAGService(
        records=records,
        index=index,
        llm=llm,
        similarity_top_k=settings.similarity_top_k,
        min_similarity_score=settings.min_similarity_score,
        reference_date=settings.reference_date,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load dataset and LlamaIndex VectorStoreIndex on startup."""
    settings = get_settings()
    app.state.settings = settings
    app.state.records = load_suppliers_csv(settings.csv_path)
    app.state.rag_service = _create_rag_service(settings)
    yield


app = FastAPI(
    title="Procurement Insight Assistant",
    description="RAG-powered supplier procurement Q&A API built with FastAPI, LlamaIndex, and Google Gemini.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health, record count, and dataset date coverage."""
    records = getattr(app.state, "records", [])
    rag_service: Optional[ProcurementRAGService] = getattr(app.state, "rag_service", None)
    ds_min, ds_max, _ = get_dataset_date_bounds(records)
    return HealthResponse(
        status="ok",
        record_count=len(records),
        index_loaded=rag_service is not None,
        llm_configured=rag_service is not None,
        dataset_date_range={
            "min_date": ds_min.isoformat() if ds_min else None,
            "max_date": ds_max.isoformat() if ds_max else None,
        },
    )


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    """Answer a natural-language procurement question grounded in suppliers.csv."""
    rag_service: Optional[ProcurementRAGService] = getattr(app.state, "rag_service", None)
    if rag_service is None:
        raise HTTPException(
            status_code=503,
            detail="LLM/Embedding service is not configured. Set GOOGLE_API_KEY in .env and restart the server.",
        )
    return rag_service.ask(payload.question)


@app.post("/reindex")
def reindex() -> dict[str, object]:
    """Force rebuild of the LlamaIndex VectorStoreIndex from suppliers.csv."""
    settings: Settings = getattr(app.state, "settings", get_settings())
    service = _create_rag_service(settings, force_rebuild=True)
    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Cannot rebuild index without GOOGLE_API_KEY configured.",
        )
    app.state.records = service.records
    app.state.rag_service = service
    return {"status": "reindexed", "record_count": len(service.records)}
