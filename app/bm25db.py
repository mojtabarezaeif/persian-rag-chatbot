from rank_bm25 import BM25Okapi

class BM25Searcher:

    def __init__(self, chunks):

        self.documents = chunks

        tokenized = [
            chunk["text"].split()
            for chunk in chunks
        ]

        self.bm25 = BM25Okapi(tokenized)

    def search(
        self,
        query,
        k=10
    ):

        scores = self.bm25.get_scores(
            query.split()
        )

        ranked = sorted(
            zip(self.documents, scores),
            key=lambda x: x[1],
            reverse=True
        )

        results = []

        for item, score in ranked[:k]:

            item = item.copy()

            item["score"] = float(score)

            results.append(item)

        return results

