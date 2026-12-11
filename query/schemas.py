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
    evidence_quote: str = Field(
        description=(
            "Copy the exact verbatim sentence(s), formula, or table row from the Context Blocks "
            "that directly states the requested answer. If ANY required part of the question is "
            "missing or only mentioned by name without its value/formula/details, write 'NONE'."
        )
    )
    abstained: bool = Field(
        description=(
            "MUST be true whenever evidence_quote is 'NONE' or the Context Blocks do not explicitly "
            "state every requested fact; false ONLY when evidence_quote directly answers the question."
        )
    )
    abstention_reason: str | None = Field(
        default=None,
        description="If abstained is true, briefly state what specific information is missing; otherwise null.",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description=(
            "Every Context Block relied on to answer the question. Must be empty [] if abstained is true."
        ),
    )
    answer: str = Field(
        description=(
            "If abstained is true, write ONLY 'Insufficient evidence in the provided documents.' "
            "and NEVER answer from outside knowledge. Otherwise, write 1-3 complete sentences "
            "answering strictly from evidence_quote and the Context Blocks, with inline citations "
            "formatted as [filename, p. X] for every claim."
        )
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Grounding confidence based strictly on how directly evidence_quote answers the question."
    )