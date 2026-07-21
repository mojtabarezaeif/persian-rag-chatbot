from app.retriever import Retriever
from app.prompt_builder import build_prompt
from app.llm import generate_answer

class RAG:

    def __init__(self, retriever: Retriever):

        self.retriever = retriever


    def ask(
        self,
        question: str,
        k: int = 3
    ):

        contexts = self.retriever.retrieve(
            question,
            k
        )


        prompt = build_prompt(
            question,
            contexts
        )


        answer = generate_answer(
            prompt
        )


        return {
            "question": question,
            "contexts": contexts,
            "answer": answer
        }