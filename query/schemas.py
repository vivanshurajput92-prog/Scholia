# query/schemas.py
from typing import Literal
from pydantic import BaseModel, Field

class Citation(BaseModel):
    ref_idx: int = Field(
        description="1-based index of the cited Context Block (e.g., 1 for [1])."
    )
    filename: str = Field(
        description="Exact PDF filename from the Context Block header."
    )
    page_label: str = Field(
        description="Exact page or page range from the Context Block header (e.g., '12' or '8-10')."
    )
    evidence_note: str = Field(
        description="Brief 1-sentence summary of the exact fact, number, or formula taken from this block."
    )


class GroundedAnswer(BaseModel):
    abstained: bool = Field(
        description=(
            "Set true FIRST if the Context Blocks lack sufficient evidence to answer "
            "the question (or only discuss unrelated topics); otherwise false."
        )
    )
    abstention_reason: str | None = Field(
        default=None,
        description="If abstained is true, briefly state what evidence is missing; otherwise null.",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description=(
            "Every Context Block relied on to answer the question. For multi-part "
            "questions, include every block used. Must be empty if abstained is true."
        ),
    )
    answer: str = Field(
        description=(
            "If abstained is true, write ONLY a brief message starting with "
            "'Insufficient evidence in the provided documents:' and NEVER answer from "
            "outside knowledge. Otherwise, write 1-3 complete, technically exact "
            "sentences answering the question strictly from the Context Blocks, "
            "including inline citations formatted as [filename, p. X] for every factual claim."
        )
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Grounding confidence based strictly on how directly the Context Blocks answer the question."
    )