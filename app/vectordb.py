import faiss
import json
import numpy as np
import os


class VectorDB:

    def __init__(self, dimension: int):

        self.index = faiss.IndexFlatL2(dimension)

        self.chunks = []

    def add(
        self,
        embeddings,
        chunks
    ):

        self.index.add(
            embeddings.astype("float32")
        )

        self.chunks = chunks

        # for chunk in chunks:

        #     self.chunks.append(
        #         {
        #             "text": chunk["text"],
        #             "page": chunk["page"]
        #         }
        #     )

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

        for score, idx in zip(distances[0], indices[0]):

            if idx != -1:

                item = self.chunks[idx].copy()

                item["score"] = float(score)

                results.append(item)

        return results

    # -------------------------
    # Save
    # -------------------------

    def save(
        self,
        index_path: str,
        chunks_path: str
    ):

        faiss.write_index(
            self.index,
            index_path
        )

        with open(
            chunks_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                self.chunks,
                f,
                ensure_ascii=False,
                indent=4
            )

    # -------------------------
    # Load
    # -------------------------

    def load(
        self,
        index_path: str,
        chunks_path: str
    ):

        self.index = faiss.read_index(
            index_path
        )

        with open(
            chunks_path,
            "r",
            encoding="utf-8"
        ) as f:

            self.chunks = json.load(f)

    def exists(
        self,
        index_path: str,
        chunks_path: str
    ):

        return (
            os.path.exists(index_path)
            and
            os.path.exists(chunks_path)
        )

    def get_chunks(self):

        return self.chunks
