"""Pydantic schemas for supplier records and API requests/responses."""

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field


class SupplierRecord(BaseModel):
    """Normalized representation of a single row from suppliers.csv."""

    row_id: int = Field(..., description="1-based data row index in suppliers.csv")
    csv_line: int = Field(..., description="1-based physical line number in suppliers.csv")
    supplier_name: str
    category: str
    region: str
    risk_score: float
    price_index: float
    contract_end_date: Optional[date] = None
    notes: str = ""

    @property
    def has_contract_end_date(self) -> bool:
        return self.contract_end_date is not None


class Citation(BaseModel):
    """A single grounded source record cited in an answer."""

    row_id: int
    csv_line: int
    supplier_name: str
    category: str
    region: str
    risk_score: float
    price_index: float
    contract_end_date: Optional[str] = None
    notes: str = ""
    retrieval_source: Literal["structured", "semantic", "hybrid"] = "hybrid"
    score: Optional[float] = None


class CoverageInfo(BaseModel):
    """Metadata describing dataset date coverage and any time-range caveats."""

    dataset_min_date: Optional[str] = None
    dataset_max_date: Optional[str] = None
    requested_start_date: Optional[str] = None
    requested_end_date: Optional[str] = None
    is_fully_covered: bool = True
    coverage_warning: Optional[str] = None
    missing_date_suppliers: list[str] = Field(default_factory=list)


class AskRequest(BaseModel):
    """Request payload for POST /ask."""

    question: str = Field(..., min_length=1, max_length=1000, description="Natural-language procurement question")


class AskResponse(BaseModel):
    """Grounded response payload for POST /ask."""

    question: str
    answer: str
    grounded: bool
    retrieval_mode: Literal["structured", "semantic", "hybrid", "out_of_scope"]
    citations: list[Citation] = Field(default_factory=list)
    coverage: Optional[CoverageInfo] = None


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    record_count: int
    index_loaded: bool
    llm_configured: bool
    dataset_date_range: dict[str, Optional[str]]
