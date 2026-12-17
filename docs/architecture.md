# System Architecture — Procurement Insight Assistant

## Design Sketch

```mermaid
flowchart TD
    CSV["suppliers.csv (41 supplier rows)"] --> Ingest["Ingestion & Normalization (app/ingest.py)"]
    Ingest --> StructStore["Normalized SupplierRecord Store"]
    Ingest --> VecIndex["LlamaIndex VectorStoreIndex (GoogleGenAIEmbedding, persisted in storage/)"]

    User["User / curl: POST /ask"] --> Guard1{"Guard 1: In-Domain Check"}
    Guard1 -- "Off-topic" --> Reject1["Return grounded=false (out_of_scope)"]
    Guard1 -- "Procurement query" --> Router["Hybrid Query Analyzer (app/retrieval.py)"]

    Router --> StructFilter["Deterministic Structured & Date-Range Filter"]
    Router --> SemRetriever["LlamaIndex VectorStoreIndex Retriever (top_k=8, min_score=0.35)"]

    StructFilter --> CovCheck["Time-Range Coverage & Missing-Date Check"]
    CovCheck --> Guard2{"Guard 2: Explicit Filter Empty?"}
    Guard2 -- "0 matches" --> Reject2["Return grounded=false + CoverageWarning"]

    StructFilter --> Merge["Merge & Deduplicate Records"]
    SemRetriever --> Merge
    Merge --> Guard3{"Guard 3: Any Records Retrieved?"}
    Guard3 -- "No records" --> Reject3["Return grounded=false (no context)"]

    Merge --> Prompt["Grounded Prompt + Row Citations + Coverage Notes"]
    Prompt --> LLM["LlamaIndex GoogleGenAI LLM (gemini-2.5-flash)"]
    LLM --> Guard4{"Guard 4: LLM Refusal Check"}
    Guard4 -- "Cannot answer" --> Reject4["Return grounded=false, citations=[]"]
    Guard4 -- "Grounded answer" --> Response["JSON Response: answer, grounded=true, citations, coverage"]
```

## Where the "Can't Answer from Data" Guard Sits

The guard operates at **four layers** rather than a single prompt instruction:

1. **Pre-Retrieval Domain Guard (`_is_likely_in_domain`)**: Rejects clearly off-topic queries (e.g., weather, sports) before calling the LLM or vector store.
2. **Structured Filter Empty Guard**: If a query specifies concrete constraints (e.g., `region`, `risk_score > X`, or a date range like `in 2030`) that match `0` rows, the API immediately returns `grounded: false` with the exact filter and date-coverage explanation instead of letting an LLM guess.
3. **Semantic Score Threshold (`MIN_SIMILARITY_SCORE`)**: Filters out low-relevance `NodeWithScore` results from LlamaIndex `VectorStoreIndex`. If no records survive, it returns `grounded: false`.
4. **LLM Grounding Prompt + Post-LLM Refusal Check**: The prompt instructs Gemini to answer strictly from retrieved `[Row <row_id>]` records and refuse when data is missing (e.g., historical multi-period pricing trends when only a single `price_index` snapshot exists). Citations are constructed directly from the retrieved `SupplierRecord` objects rather than trusting LLM-generated IDs.
