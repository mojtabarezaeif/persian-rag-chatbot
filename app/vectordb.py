import faiss
import numpy as np


class VectorDB:

    def __init__(self, dimension: int):

        self.index = faiss.IndexFlatL2(dimension)

    def add(self, embeddings: np.ndarray):

        self.index.add(embeddings.astype("float32"))

    def search(self, query_embedding: np.ndarray, k: int = 3):

        distances, indices = self.index.search(
            query_embedding.astype("float32"),
            k
        )

        return distances, indices