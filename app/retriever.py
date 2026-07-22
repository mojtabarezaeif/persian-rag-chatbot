from sentence_transformers import CrossEncoder
from app.embeddings import create_query_embedding
from app.bm25db import BM25Searcher

class Retriever:

    def __init__(self, db):

        self.db = db

        print("Loading CrossEncoder...")

        print("CrossEncoder Loaded.")

        print("Loading BM25...")

        self.bm25 = BM25Searcher(
            self.db.get_chunks()
        )

        print("BM25 Loaded.")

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

        # -------------------------
        # FAISS Search
        # -------------------------
        candidates = self.db.search(
            query_embedding,
            k=10
        )

        # -------------------------
        # BM25 Search
        # -------------------------
        bm25_candidates = self.bm25.search(
            question,
            k=10
        )

        # -------------------------
        # Merge Results
        # -------------------------
        merged = {}

        for item in candidates:
            merged[item["text"]] = item

        for item in bm25_candidates:
            merged.setdefault(
                item["text"],
                item
            )

        candidates = list(
            merged.values()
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
        
        for r in results:
            print(r)
            
        return results