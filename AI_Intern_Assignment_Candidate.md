# AI Intern Assignment — Procurement Insight Assistant

Expected effort: ~4 hours. Turnaround: 3 days from receipt.

Use of AI coding assistants (Copilot, Claude, ChatGPT, etc.) is explicitly allowed and encouraged — just disclose what you used in your write-up, and be ready to explain any code you submit.

## The Assignment

Build a small service that answers natural-language questions about a supplier/procurement dataset using retrieval-augmented generation (RAG) — grounding an LLM's answers in real data rather than letting it hallucinate.

**Dataset:** `suppliers.csv` (provided) — supplier records with fields: supplier name, category, region, risk score, price index, contract end date, notes.

**Scenario:** Build an API that lets a user ask questions like:

- "Which suppliers in APAC have a risk score above 7?"
- "Summarize the suppliers whose contracts expire in the next 6 months."
- "Compare pricing trends between the top 3 suppliers in the Electronics category."

**Requirements:**

1. **Data ingestion** — load the provided CSV and index it in a way that supports retrieval (embeddings + a vector store, or a simpler structured-query approach — your choice, but justify it in the write-up).
2. **Query endpoint** — a single REST endpoint (e.g. `POST /ask`) that takes a natural-language question and returns a grounded answer, citing which rows/records it used.
3. **LLM integration** — use any LLM API (OpenAI, Anthropic, or a local model) to generate the final answer from retrieved context. Handle the case where the question can't be answered from the data (don't let the model make things up).
4. **One deliberately ambiguous piece**: the spec doesn't say what to do when a question spans a time range not fully covered by the data (e.g. contract dates). Decide how to handle it and document your reasoning — we're interested in how you handle ambiguity, not which choice you make.
5. **Design sketch** — before or alongside coding, produce a short architecture diagram (hand-drawn, Excalidraw, draw.io, or a photo of a whiteboard sketch is fine) showing the flow: CSV → index/store → retrieval → LLM → response, and where the "can't answer from data" guard sits. Include it in your submission. This is to see how you think about system shape before writing code, not to judge drawing skill.

**Stack:** Python/FastAPI, required.

**Out of scope (don't build):** auth, a frontend UI, deployment/infra. A `curl` or Postman-testable endpoint is sufficient.

## What to Submit

1. A git repo (zip or link) with working code and a `README.md` containing:
   - Setup/run instructions
   - Which LLM/embedding provider you used and why
   - How you handled the ambiguous time-range case
   - What you'd improve with more time
   - **Which AI coding tools you used and how** (e.g. "used Copilot for boilerplate, Claude for debugging the embedding mismatch") — no penalty for using them, but be specific.
2. A short (2–3 min) screen recording OR 5–10 sample question/answer pairs showing the API working — whichever is faster for you.

**Deadline:** 3 days from receipt. We're not grading on polish, so don't over-invest beyond the ~4 hour target.

After you submit, we'll schedule a short call to walk through your solution together.
