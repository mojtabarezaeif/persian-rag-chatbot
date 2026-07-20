from fastapi import FastAPI

from app.loader import load_pdf
from app.chunker import chunk_text
from app.embeddings import (
    create_embeddings,
    create_query_embedding
)
from app.vectordb import VectorDB

app = FastAPI(
    title="Persian RAG Chatbot",
    version="1.0.0",
    description="Persian PDF Question Answering System"
)


@app.get("/")
def root():
    return {
        "message": "Persian RAG Chatbot API"
    }


if __name__ == "__main__":

    db = VectorDB(384)

    # -----------------------------
    # Load Existing Vector Database
    # -----------------------------

    if db.exists(
        "storage/faiss.index",
        "storage/chunks.json"
    ):

        db.load(
            "storage/faiss.index",
            "storage/chunks.json"
        )

        print("Vector Database Loaded Successfully.")

    else:

        print("Building Vector Database...")

        text = load_pdf(
            "data/Report.pdf"
        )

        chunks = chunk_text(
            text,
            chunk_size=500,
            overlap=100
        )

        print(f"Number of Chunks: {len(chunks)}")

        embeddings = create_embeddings(
            chunks
        )

        print(
            f"Embedding Shape: {embeddings.shape}"
        )

        db.add(
            embeddings,
            chunks
        )

        db.save(
            "storage/faiss.index",
            "storage/chunks.json"
        )

        print("Vector Database Saved.")

    # -----------------------------
    # Search
    # -----------------------------

    query = "شاتر چیست؟"

    query_embedding = create_query_embedding(
        query
    )

    results = db.search(
        query_embedding,
        k=3
    )

    print()

    print("=" * 60)

    print("Search Results")

    print("=" * 60)

    for i, chunk in enumerate(
        results,
        start=1
    ):

        print()

        print(f"Result {i}")

        print("-" * 30)

        print(chunk)