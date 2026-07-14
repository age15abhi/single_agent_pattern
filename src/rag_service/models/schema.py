from pydantic import BaseModel, Field
from dataclasses import dataclass
from typing import Any

@dataclass
class RAGDeps:
    """Production dependencies containing our active database collection."""
    vector_collection: Any  # Keeps the live ChromaDB collection handle accessible

class SourceReference(BaseModel):
    document_index: int = Field(description="The index reference identifier of the document.")
    relevant_text: str = Field(description="The matching extracted chunk text snippet used.")
    relevance_score: float = Field(description="The similarity matching score (0.0 to 1.0).")

class QAResponse(BaseModel):
    answer: str = Field(description="Synthesised answer derived strictly from context documents.")
    sources: list[SourceReference] = Field(description="List of all reference sources utilized.")
    confidence: float = Field(description="Confidence rating of your answer based on context accuracy.")

