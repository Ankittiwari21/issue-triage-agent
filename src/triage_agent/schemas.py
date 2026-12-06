from typing import Literal

from pydantic import BaseModel, Field


class RawDocument(BaseModel):
    """A single cleaned GitHub issue or documentation page."""

    doc_id: str
    source_type: Literal["issue", "doc"]
    title: str
    body: str
    labels: list[str] = Field(default_factory=list)
    url: str
    created_at: str | None = None


class DocumentChunk(BaseModel):
    """A chunked piece of a RawDocument ready for BM25 and vector indexing."""

    chunk_id: str
    doc_id: str
    source_type: Literal["issue", "doc"]
    title: str
    section_header: str = ""
    labels: list[str] = Field(default_factory=list)
    url: str
    text: str
    char_count: int