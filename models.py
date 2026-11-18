
from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)


class RetrievedChunk(BaseModel):
    rank: int
    score: float
    chunk_id: str
    text: str
    metadata: dict[str, Any]


class QueryResponse(BaseModel):
    question: str
    model: str
    collection: str
    results: list[RetrievedChunk]


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=10)


class Citation(BaseModel):
    chunk_id: str
    score: float | None = None
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class AskResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    citations: list[str]

    # Temporary citation keys used by the model
    citation_keys: list[int] = Field(default_factory=list)

    # Resolved citation/reference metadata
    references: list[dict[str, Any]] = Field(default_factory=list)

    generation_model: str
    embedding_model: str
    collection: str
    retrieved_chunks: list[dict[str, Any]]
    completeness: dict[str, Any] = Field(default_factory=dict)
