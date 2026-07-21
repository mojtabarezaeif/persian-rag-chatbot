from app.embeddings import create_query_embedding
from app.vectordb import VectorDB


class Retriever:

    def __init__(self, db: VectorDB):

        self.db = db

    def retrieve(
        self,
        question: str,
        k: int = 3
    ):

        query_embedding = create_query_embedding(
            question
        )

        results = self.db.search(
            query_embedding,
            k
        )

        return results