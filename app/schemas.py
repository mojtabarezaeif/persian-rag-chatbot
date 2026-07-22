from pydantic import BaseModel


class RetrievedChunk(BaseModel):

    text: str
    page: int
    score: float
    rerank_score: float


class QuestionRequest(BaseModel):

    question: str


class QuestionResponse(BaseModel):

    question: str
    contexts: list[RetrievedChunk]
    answer: str