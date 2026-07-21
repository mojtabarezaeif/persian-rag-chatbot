from sentence_transformers import CrossEncoder

from app.embeddings import create_query_embedding


class Retriever:

    def __init__(self, db):

        self.db = db

        print("Loading CrossEncoder...")

        self.reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

        print("CrossEncoder Loaded.")

    def retrieve(
        self,
        question: str,
        k: int = 3
    ):

        query_embedding = create_query_embedding(
            question
        )

        # مرحله اول
        candidates = self.db.search(
            query_embedding,
            k=10
        )

        # مرحله دوم (Re-ranking)
        pairs = [
            (question, item["text"])
            for item in candidates
        ]

        scores = self.reranker.predict(
            pairs
        )

        ranked = sorted(
            zip(candidates, scores),
            key=lambda x: x[1],
            reverse=True
        )

        results = []

        for item, score in ranked[:k]:

            item = item.copy()

            item["rerank_score"] = float(score)

            results.append(item)

        return results