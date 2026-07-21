from pydantic import BaseModel


class QuestionRequest(BaseModel):
    question: str


class ContextItem(BaseModel):
    text: str
    page: int
    score: float
    rerank_score: float


class QuestionResponse(BaseModel):
    question: str
    contexts: list[ContextItem]
    answer: str