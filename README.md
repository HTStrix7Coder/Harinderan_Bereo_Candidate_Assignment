# Procurement Insight Assistant

A RAG-powered procurement Q&A service built with **FastAPI**, **LlamaIndex**, and **Google Gemini** that answers natural-language questions grounded in `suppliers.csv`.

## Architecture

See [docs/architecture.md](docs/architecture.md) for the full design sketch and multi-layer "can't answer from data" guardrails.

At a high level:
1. **Ingestion (`app/ingest.py`)**: Parses `suppliers.csv` (41 supplier rows), normalizes fields and missing dates, converts each row into a LlamaIndex `TextNode` with structured metadata, and persists a `VectorStoreIndex` in `storage/` (auto-rebuilding when the CSV SHA-256 hash changes).
2. **Hybrid Retrieval (`app/retrieval.py`)**: Combines deterministic structured/date-range filtering (for exact numeric comparisons, top-N rankings, and contract date windows) with LlamaIndex `VectorStoreIndex` semantic retrieval over supplier profiles and `notes`.
3. **API (`app/main.py`)**: Exposes `GET /health`, `POST /ask`, and `POST /reindex`.

---

## Setup & Run Instructions

1. **Install dependencies** in your virtual environment:
   ```bash
   pip install -r requirements.txt
   # or with uv:
   uv pip install -r requirements.txt
   ```

2. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set your `GOOGLE_API_KEY`.

3. **Run the FastAPI server**:
   ```bash
   uvicorn app.main:app --reload
   ```
   Interactive OpenAPI docs will be available at `http://127.0.0.1:8000/docs`.

4. **Query the API**:
   ```bash
   curl -X POST http://127.0.0.1:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "Which suppliers in APAC have a risk score above 7?"}'
   ```

5. **Run the test suite** (uses LlamaIndex `MockLLM` and `MockEmbedding` — no API key required):
   ```bash
   pytest -v
   ```

---

## LLM & Embedding Provider Choice

- **LLM**: `gemini 4 hydrogen` via `llama-index-llms-google-genai` (`GoogleGenAI`)
- **Embeddings**: `text-embedding-004` via `llama-index-embeddings-google-genai` (`GoogleGenAIEmbedding`)

**Why Gemini + LlamaIndex?**
- `gemini-2.5-flash` offers low latency, strong instruction-following for strict citation/grounding prompts, and generous free-tier/cost efficiency for prototyping.
- LlamaIndex provides clean `TextNode` metadata modeling, local `StorageContext` persistence (no external vector DB infrastructure needed for a 41-row CSV), and swappable `LLM`/`BaseEmbedding` abstractions that allow deterministic offline testing with `MockLLM` and `MockEmbedding`.

**Why Hybrid Retrieval over Pure Vector Search?**
Pure vector similarity (`top_k`) struggles with exact numeric predicates (`risk_score > 7`), top-N rankings (`top 3 suppliers in Electronics`), and date-window queries (`next 6 months`). Pairing deterministic structured filtering with LlamaIndex's `VectorStoreIndex` gives exact recall on structured constraints while preserving semantic search over unstructured `notes` (e.g., *"tariffs"*, *"chip shortage"*, *"single-source"*).

---

## Handling the Ambiguous Time-Range Case

In `suppliers.csv`, `contract_end_date` values span **`2026-02-14` to `2028-04-04`**, and two records (**Blue Harbor Textiles** and **Crescent Energy Parts**) have blank `contract_end_date` values.

When a user asks a time-bound question whose range is not fully covered by the dataset (e.g., *"contracts expiring in the next 5 years"* or *"contracts expiring in 2030"*), the service:
1. **Never guesses or extrapolates** dates beyond `2028-04-04`, and never fabricates dates for records with missing `contract_end_date`.
2. **Returns partial matches with an explicit `coverage` object** (`is_fully_covered: false`, `dataset_min_date`, `dataset_max_date`, and a human-readable `coverage_warning` injected into both the API JSON and the LLM prompt).
3. **Discloses missing-date records** (`missing_date_suppliers`) whenever a date-range query runs, so analysts know those suppliers were excluded from strict date matching and require manual/legal follow-up.
4. **Rejects completely out-of-range queries** (e.g., `in 2030`, where 0 rows match) with `grounded: false` and `citations: []`.

---

## What I Would Improve With More Time

- **True LlamaIndex Function-Calling Agent / NL-to-SQL**: Replace regex-based structured filter extraction with a LlamaIndex `FunctionAgent` or `NLSQLTableQueryEngine` backed by SQLite/DuckDB so arbitrary boolean combinations (`(APAC OR EMEA) AND risk > 6`) are handled without regex rules.
- **Persistent Vector Store & Incremental Updates**: Swap local JSON `StorageContext` for Qdrant or pgvector if the dataset grows beyond a few thousand rows.
- **Evaluation Harness**: Add an automated RAGAS / LlamaIndex evaluation suite measuring faithfulness, context recall, and refusal accuracy on adversarial out-of-scope questions.
- **Data Quality Cleaning**: Surface data anomalies (e.g., row 32 `Sapphire Dye Works` having `2026-08-30` in `contract_end_date` while its `notes` state `"No contract end date on file"`) as structured data-quality warnings.

---

## AI Coding Tools Used

- **Antigravity (Gemini)**: Used to scaffold the FastAPI + LlamaIndex project structure, implement the CSV ingestion/normalization and hybrid retrieval logic, write the `pytest` suite using LlamaIndex `MockLLM`/`MockEmbedding`, and draft the architecture diagram and documentation.

---

## Sample Question / Answer Pairs (Expected Behavior)

1. **`"Which suppliers in APAC have a risk score above 7?"`**
   - *Mode*: `hybrid` / `structured` | *Grounded*: `true`
   - *Citations*: 6 rows — Northwind Components (Row 1, 8.2), Rinko Electronics (Row 5, 9.1), Orion Semiconductors (Row 8, 7.5), Tatsu Robotics (Row 11, 8.8), Atlas Circuit Boards (Row 21, 8.5), Vanguard Microchips (Row 30, 9.3).
2. **`"Summarize the suppliers whose contracts expire in the next 6 months."`** *(with reference date `2026-12-16`)*
   - *Mode*: `structured` | *Grounded*: `true`
   - *Coverage*: `is_fully_covered: true`, `missing_date_suppliers: ["Blue Harbor Textiles", "Crescent Energy Parts"]`
   - *Citations*: Suppliers with `contract_end_date` between `2026-12-16` and `2027-06-16` (Meridian Packaging, Northwind Components, Alpine Steel Works, Silverline Chemicals, Bamboo Grove Textiles, Harbor Point Steel, Ironclad Fasteners, and Granite Freight).
3. **`"Compare pricing trends between the top 3 suppliers in the Electronics category."`**
   - *Mode*: `structured` | *Grounded*: `true`
   - *Citations*: Vanguard Microchips (128.9), Tatsu Robotics (125.0), Atlas Circuit Boards (122.4). The LLM explicitly notes that `suppliers.csv` contains a single `price_index` snapshot rather than historical time-series trends.
4. **`"Which suppliers have tariff or chip shortage risks?"`**
   - *Mode*: `semantic` | *Grounded*: `true`
   - *Citations*: Semantic matches from `VectorStoreIndex` including Orion Semiconductors (Row 8, chip shortage) and Harbor Point Steel (Row 19, tariffs).
5. **`"Which contracts expire in 2030?"`**
   - *Mode*: `structured` | *Grounded*: `false`
   - *Citations*: `[]` | *Coverage*: `is_fully_covered: false`, warning that dataset only covers `2026-02-14` to `2028-04-04`.
6. **`"What is the weather forecast for Tokyo tomorrow?"`**
   - *Mode*: `out_of_scope` | *Grounded*: `false`
   - *Citations*: `[]` | Refuses to answer outside the supplier dataset.
