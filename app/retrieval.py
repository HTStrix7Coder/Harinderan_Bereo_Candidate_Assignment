"""Hybrid LlamaIndex retrieval, structured filtering, time-range coverage checks, and grounding guards."""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional

from llama_index.core import VectorStoreIndex
from llama_index.core.llms import LLM
from llama_index.core.schema import NodeWithScore

from app.models import AskResponse, Citation, CoverageInfo, SupplierRecord

# Domain keywords used as a lightweight pre-retrieval sanity check for completely off-topic queries
_PROCUREMENT_KEYWORDS = {
    "supplier",
    "suppliers",
    "vendor",
    "vendors",
    "procurement",
    "contract",
    "contracts",
    "risk",
    "price",
    "pricing",
    "index",
    "region",
    "category",
    "apac",
    "emea",
    "north america",
    "south america",
    "electronics",
    "raw materials",
    "logistics",
    "machinery",
    "textiles",
    "packaging",
    "food",
    "beverage",
    "expire",
    "expiring",
    "expires",
    "expiration",
    "renewal",
    "shipment",
    "shipments",
    "tariff",
    "tariffs",
    "chip",
    "single-source",
    "backup",
    "quality",
    "sla",
    "compliance",
    "notes",
    "dataset",
    "compare",
    "top",
    "highest",
    "lowest",
    "average",
    "summary",
    "summarize",
    "list",
    "how many",
}


def _add_months(start: date, months: int) -> date:
    """Add calendar months to a date, clamping to the end of the target month."""
    total_months = start.month - 1 + months
    year = start.year + total_months // 12
    month = total_months % 12 + 1
    day = min(start.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


@dataclass
class StructuredQueryResult:
    """Result of deterministic structured/time-range filtering over supplier records."""

    is_structured: bool
    matched_records: list[SupplierRecord]
    coverage: Optional[CoverageInfo]
    filter_description: str
    top_n: Optional[int] = None
    has_explicit_empty_filter: bool = False


def get_dataset_date_bounds(records: list[SupplierRecord]) -> tuple[Optional[date], Optional[date], list[str]]:
    """Return (min_date, max_date, missing_date_supplier_names)."""
    dates = [r.contract_end_date for r in records if r.contract_end_date is not None]
    missing = [r.supplier_name for r in records if r.contract_end_date is None]
    if not dates:
        return None, None, missing
    return min(dates), max(dates), missing


def _extract_time_range(question: str, ref_date: date) -> tuple[Optional[date], Optional[date], bool]:
    """Extract requested (start_date, end_date, is_time_query) from natural language."""
    q = question.lower()
    is_time_query = any(
        kw in q for kw in ("contract", "expire", "expiring", "expires", "expiration", "date", "month", "year", "before", "after", "between")
    )

    # Pattern: "between YYYY-MM-DD and YYYY-MM-DD"
    between_match = re.search(r"between\s+(\d{4}-\d{2}-\d{2})\s+and\s+(\d{4}-\d{2}-\d{2})", q)
    if between_match:
        d1 = date.fromisoformat(between_match.group(1))
        d2 = date.fromisoformat(between_match.group(2))
        return min(d1, d2), max(d1, d2), True

    # Pattern: "next N months" / "next N years" / "next N days"
    next_match = re.search(r"(?:next|within|in the next)\s+(\d+)\s+(day|days|week|weeks|month|months|year|years)", q)
    if next_match:
        qty = int(next_match.group(1))
        unit = next_match.group(2)
        if unit.startswith("day"):
            return ref_date, ref_date + timedelta(days=qty), True
        if unit.startswith("week"):
            return ref_date, ref_date + timedelta(weeks=qty), True
        if unit.startswith("month"):
            return ref_date, _add_months(ref_date, qty), True
        if unit.startswith("year"):
            return ref_date, _add_months(ref_date, qty * 12), True

    # Pattern: "in YYYY" (e.g., "in 2027" or "in 2029")
    year_match = re.search(r"\b(?:in|during|for)\s+(20\d{2})\b", q)
    if year_match:
        yr = int(year_match.group(1))
        return date(yr, 1, 1), date(yr, 12, 31), True

    # Pattern: "before YYYY-MM-DD" or "after YYYY-MM-DD"
    before_match = re.search(r"before\s+(\d{4}-\d{2}-\d{2})", q)
    if before_match:
        return None, date.fromisoformat(before_match.group(1)), True

    after_match = re.search(r"after\s+(\d{4}-\d{2}-\d{2})", q)
    if after_match:
        return date.fromisoformat(after_match.group(1)), None, True

    return None, None, is_time_query


def analyze_and_filter_records(
    question: str,
    records: list[SupplierRecord],
    ref_date: date,
) -> StructuredQueryResult:
    """Apply deterministic filters (region, category, risk, price, top-N, date range) to supplier records."""
    q = question.lower()
    filtered = list(records)
    applied_filters: list[str] = []

    # 1. Region filter
    known_regions = sorted({r.region for r in records})
    matched_regions = [reg for reg in known_regions if reg.lower() in q]
    if matched_regions:
        filtered = [r for r in filtered if r.region in matched_regions]
        applied_filters.append(f"region in {matched_regions}")

    # 2. Category filter
    known_categories = sorted({r.category for r in records})
    matched_categories = [cat for cat in known_categories if cat.lower() in q]
    if matched_categories:
        filtered = [r for r in filtered if r.category in matched_categories]
        applied_filters.append(f"category in {matched_categories}")

    # 3. Direct supplier name mention
    matched_names = [r.supplier_name for r in records if r.supplier_name.lower() in q]
    if matched_names:
        filtered = [r for r in filtered if r.supplier_name in matched_names]
        applied_filters.append(f"supplier_name in {matched_names}")

    # 4. Risk score comparisons
    risk_gt = re.search(r"risk(?:\s+score)?\s*(?:above|greater than|over|more than|>|>=)\s*(\d+(?:\.\d+)?)", q)
    if risk_gt:
        threshold = float(risk_gt.group(1))
        inclusive = ">=" in risk_gt.group(0)
        filtered = [r for r in filtered if (r.risk_score >= threshold if inclusive else r.risk_score > threshold)]
        applied_filters.append(f"risk_score {'>=' if inclusive else '>'} {threshold}")

    risk_lt = re.search(r"risk(?:\s+score)?\s*(?:below|less than|under|<|<=)\s*(\d+(?:\.\d+)?)", q)
    if risk_lt:
        threshold = float(risk_lt.group(1))
        inclusive = "<=" in risk_lt.group(0)
        filtered = [r for r in filtered if (r.risk_score <= threshold if inclusive else r.risk_score < threshold)]
        applied_filters.append(f"risk_score {'<=' if inclusive else '<'} {threshold}")

    # 5. Price index comparisons
    price_gt = re.search(r"price(?:\s+index)?\s*(?:above|greater than|over|more than|>|>=)\s*(\d+(?:\.\d+)?)", q)
    if price_gt:
        threshold = float(price_gt.group(1))
        filtered = [r for r in filtered if r.price_index > threshold]
        applied_filters.append(f"price_index > {threshold}")

    price_lt = re.search(r"price(?:\s+index)?\s*(?:below|less than|under|<|<=)\s*(\d+(?:\.\d+)?)", q)
    if price_lt:
        threshold = float(price_lt.group(1))
        filtered = [r for r in filtered if r.price_index < threshold]
        applied_filters.append(f"price_index < {threshold}")

    # 6. Time-range filter & coverage check
    req_start, req_end, is_time_query = _extract_time_range(question, ref_date)
    ds_min, ds_max, missing_date_suppliers = get_dataset_date_bounds(records)
    coverage: Optional[CoverageInfo] = None

    if req_start is not None or req_end is not None or is_time_query:
        is_fully_covered = True
        warnings: list[str] = []

        if ds_min and ds_max:
            if req_start and req_start < ds_min:
                is_fully_covered = False
                warnings.append(
                    f"Requested start date ({req_start.isoformat()}) precedes the earliest contract_end_date in the dataset ({ds_min.isoformat()})."
                )
            if req_end and req_end > ds_max:
                is_fully_covered = False
                warnings.append(
                    f"Requested end date ({req_end.isoformat()}) extends beyond the latest contract_end_date in the dataset ({ds_max.isoformat()})."
                )
            if req_start and req_end and (req_end < ds_min or req_start > ds_max):
                is_fully_covered = False
                warnings.append(
                    f"Requested range ({req_start.isoformat()} to {req_end.isoformat()}) falls completely outside the dataset's contract_end_date coverage ({ds_min.isoformat()} to {ds_max.isoformat()})."
                )

        if missing_date_suppliers:
            warnings.append(
                f"{len(missing_date_suppliers)} supplier(s) have no contract_end_date on file ({', '.join(missing_date_suppliers)}) and are excluded from strict date-range matches."
            )

        coverage = CoverageInfo(
            dataset_min_date=ds_min.isoformat() if ds_min else None,
            dataset_max_date=ds_max.isoformat() if ds_max else None,
            requested_start_date=req_start.isoformat() if req_start else None,
            requested_end_date=req_end.isoformat() if req_end else None,
            is_fully_covered=is_fully_covered,
            coverage_warning=" ".join(warnings) if warnings else None,
            missing_date_suppliers=missing_date_suppliers,
        )

        if req_start is not None or req_end is not None:
            date_filtered: list[SupplierRecord] = []
            for r in filtered:
                if r.contract_end_date is None:
                    continue
                if req_start and r.contract_end_date < req_start:
                    continue
                if req_end and r.contract_end_date > req_end:
                    continue
                date_filtered.append(r)
            filtered = sorted(date_filtered, key=lambda r: r.contract_end_date or date.max)
            applied_filters.append(
                f"contract_end_date in [{req_start.isoformat() if req_start else '-inf'}, {req_end.isoformat() if req_end else '+inf'}]"
            )

    # 7. Top-N ranking (e.g., "top 3 suppliers in Electronics")
    top_n: Optional[int] = None
    top_match = re.search(r"\btop\s+(\d+)\b", q)
    if top_match:
        top_n = int(top_match.group(1))
        if "risk" in q:
            filtered = sorted(filtered, key=lambda r: r.risk_score, reverse=True)[:top_n]
            applied_filters.append(f"top {top_n} by risk_score desc")
        elif "price" in q or "pricing" in q:
            filtered = sorted(filtered, key=lambda r: r.price_index, reverse=True)[:top_n]
            applied_filters.append(f"top {top_n} by price_index desc")
        else:
            # Default ranking by risk_score desc if unspecified
            filtered = sorted(filtered, key=lambda r: r.risk_score, reverse=True)[:top_n]
            applied_filters.append(f"top {top_n} by risk_score desc")

    is_structured = len(applied_filters) > 0
    has_explicit_empty_filter = is_structured and len(filtered) == 0

    return StructuredQueryResult(
        is_structured=is_structured,
        matched_records=filtered if is_structured else [],
        coverage=coverage,
        filter_description="; ".join(applied_filters),
        top_n=top_n,
        has_explicit_empty_filter=has_explicit_empty_filter,
    )


def _is_likely_in_domain(question: str, records: list[SupplierRecord]) -> bool:
    """Return True if the question mentions procurement terms or any known entity from the CSV."""
    q = question.lower()
    if any(kw in q for kw in _PROCUREMENT_KEYWORDS):
        return True
    for r in records:
        if r.supplier_name.lower() in q or r.category.lower() in q or r.region.lower() in q:
            return True
    return False


def _record_to_citation(
    record: SupplierRecord,
    source: str,
    score: Optional[float] = None,
) -> Citation:
    return Citation(
        row_id=record.row_id,
        csv_line=record.csv_line,
        supplier_name=record.supplier_name,
        category=record.category,
        region=record.region,
        risk_score=record.risk_score,
        price_index=record.price_index,
        contract_end_date=record.contract_end_date.isoformat() if record.contract_end_date else None,
        notes=record.notes,
        retrieval_source=source,  # type: ignore[arg-type]
        score=round(score, 4) if score is not None else None,
    )


class ProcurementRAGService:
    """Hybrid LlamaIndex RAG service combining structured CSV queries and VectorStoreIndex retrieval."""

    def __init__(
        self,
        records: list[SupplierRecord],
        index: VectorStoreIndex,
        llm: LLM,
        similarity_top_k: int = 8,
        min_similarity_score: float = 0.35,
        reference_date: Optional[date] = None,
    ) -> None:
        self.records = records
        self._records_by_row_id = {r.row_id: r for r in records}
        self.index = index
        self.llm = llm
        self.similarity_top_k = similarity_top_k
        self.min_similarity_score = min_similarity_score
        self.reference_date = reference_date

    def _semantic_retrieve(self, question: str) -> list[tuple[SupplierRecord, Optional[float]]]:
        """Retrieve relevant supplier records via LlamaIndex VectorStoreIndex."""
        retriever = self.index.as_retriever(similarity_top_k=self.similarity_top_k)
        nodes: list[NodeWithScore] = retriever.retrieve(question)

        results: list[tuple[SupplierRecord, Optional[float]]] = []
        for nws in nodes:
            score = nws.score
            if score is not None and score < self.min_similarity_score:
                continue
            row_id = nws.node.metadata.get("row_id")
            if row_id in self._records_by_row_id:
                results.append((self._records_by_row_id[row_id], score))
        return results

    def _build_prompt(
        self,
        question: str,
        records: list[SupplierRecord],
        coverage: Optional[CoverageInfo],
        filter_description: str,
    ) -> str:
        """Build a strictly grounded prompt for the LLM."""
        context_lines = []
        for r in records:
            cdate = r.contract_end_date.isoformat() if r.contract_end_date else "MISSING (not finalized)"
            context_lines.append(
                f"- [Row {r.row_id}, CSV line {r.csv_line}] {r.supplier_name} | "
                f"Category: {r.category} | Region: {r.region} | "
                f"Risk Score: {r.risk_score} | Price Index: {r.price_index} | "
                f"Contract End Date: {cdate} | Notes: {r.notes}"
            )
        context_block = "\n".join(context_lines)

        coverage_block = ""
        if coverage and coverage.coverage_warning:
            coverage_block = f"\nTIME-RANGE COVERAGE NOTE:\n{coverage.coverage_warning}\n"

        filter_block = f"\nAPPLIED FILTERS: {filter_description}\n" if filter_description else ""

        return (
            "You are a Procurement Insight Assistant. Answer the user's question strictly and exclusively "
            "using the retrieved supplier records below.\n\n"
            "STRICT GROUNDING RULES:\n"
            "1. Only cite suppliers, numbers, dates, and notes that appear verbatim in the RETRIEVED RECORDS.\n"
            "2. Cite each referenced supplier with its [Row <row_id>] tag.\n"
            "3. If the dataset lacks information needed to fully answer (for example, historical multi-period pricing trends when only a single price_index snapshot is present, or dates outside the dataset's coverage), explicitly state that limitation instead of inventing data.\n"
            "4. If the question cannot be answered from the retrieved records at all, respond exactly with: "
            "\"I cannot answer this question from the available supplier dataset.\" followed by a brief explanation of what is missing.\n"
            f"{filter_block}"
            f"{coverage_block}\n"
            f"RETRIEVED RECORDS ({len(records)}):\n{context_block}\n\n"
            f"USER QUESTION: {question}\n\n"
            "ANSWER:"
        )

    def ask(self, question: str) -> AskResponse:
        """Answer a natural-language question with grounded citations and guardrails."""
        ref_date = self.reference_date or date.today()

        # Guard 1: Out-of-domain check before hitting the LLM
        if not _is_likely_in_domain(question, self.records):
            return AskResponse(
                question=question,
                answer=(
                    "I cannot answer this question from the available supplier dataset. "
                    "The dataset only contains supplier procurement records (names, categories, regions, "
                    "risk scores, price indices, contract end dates, and notes)."
                ),
                grounded=False,
                retrieval_mode="out_of_scope",
                citations=[],
                coverage=None,
            )

        structured = analyze_and_filter_records(question, self.records, ref_date)

        # Guard 2: Explicit structured/time-range filter matched 0 rows
        if structured.has_explicit_empty_filter:
            warning = (
                structured.coverage.coverage_warning
                if structured.coverage and structured.coverage.coverage_warning
                else "No supplier records matched the specified criteria."
            )
            return AskResponse(
                question=question,
                answer=f"I cannot answer this question with matching supplier records because 0 rows matched ({structured.filter_description}). {warning}".strip(),
                grounded=False,
                retrieval_mode="structured",
                citations=[],
                coverage=structured.coverage,
            )

        # Semantic retrieval via LlamaIndex VectorStoreIndex
        semantic_hits = self._semantic_retrieve(question)

        # Combine structured & semantic results
        citations_by_row: dict[int, Citation] = {}
        selected_records: list[SupplierRecord] = []

        if structured.is_structured and structured.matched_records:
            semantic_scores = {r.row_id: s for r, s in semantic_hits}
            for r in structured.matched_records:
                selected_records.append(r)
                source = "hybrid" if r.row_id in semantic_scores else "structured"
                citations_by_row[r.row_id] = _record_to_citation(r, source=source, score=semantic_scores.get(r.row_id))
            retrieval_mode = "hybrid" if any(c.retrieval_source == "hybrid" for c in citations_by_row.values()) else "structured"
        else:
            for r, score in semantic_hits:
                selected_records.append(r)
                citations_by_row[r.row_id] = _record_to_citation(r, source="semantic", score=score)
            retrieval_mode = "semantic"

        # Guard 3: Neither structured nor semantic retrieval returned any records
        if not selected_records:
            return AskResponse(
                question=question,
                answer="I cannot answer this question from the available supplier dataset because no relevant supplier records were retrieved.",
                grounded=False,
                retrieval_mode="out_of_scope",
                citations=[],
                coverage=structured.coverage,
            )

        prompt = self._build_prompt(
            question=question,
            records=selected_records,
            coverage=structured.coverage,
            filter_description=structured.filter_description,
        )
        llm_response = self.llm.complete(prompt)
        answer_text = str(llm_response).strip()

        # Guard 4: If the LLM itself determined the data cannot answer the question
        cannot_answer = answer_text.lower().startswith("i cannot answer this question from the available supplier dataset")

        return AskResponse(
            question=question,
            answer=answer_text,
            grounded=not cannot_answer,
            retrieval_mode=retrieval_mode,  # type: ignore[arg-type]
            citations=[] if cannot_answer else list(citations_by_row.values()),
            coverage=structured.coverage,
        )
