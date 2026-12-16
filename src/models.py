"""Public Pydantic contracts required by the RAG subject."""

import uuid

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """Locate a source span in the original corpus file."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """Represent one question awaiting an answer."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Represent a question with reference sources and an answer."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Represent the official dataset's collection of questions."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Store ranked retrieved source locations for one question."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Extend retrieval results with an answer grounded in the sources."""

    answer: str


class StudentSearchResults(BaseModel):
    """Represent the official batch search result JSON format."""

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Represent the official batch answer result JSON format."""

    search_results: list[MinimalAnswer]
    k: int
