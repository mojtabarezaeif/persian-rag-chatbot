from pydantic import BaseModel


class QuestionRequest(BaseModel):

    question: str


class QuestionResponse(BaseModel):

    question: str

    contexts: list[str]

    answer: str