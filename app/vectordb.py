import faiss
import numpy as np


class VectorDB:

    def __init__(self, dimension: int):

        self.index = faiss.IndexFlatL2(dimension)

        self.chunks = []

    def add(self, embeddings: np.ndarray, chunks: list[str]):

        self.index.add(
            embeddings.astype("float32")
        )

        self.chunks.extend(chunks)

    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 3
    ):

        distances, indices = self.index.search(
            query_embedding.astype("float32"),
            k
        )

        results = []

        for idx in indices[0]:

            results.append(
                self.chunks[idx]
            )

        return results