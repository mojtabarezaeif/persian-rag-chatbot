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

    # -----------------------------------
    # Load PDF
    # -----------------------------------
    text = load_pdf("data/Report.pdf")

    # -----------------------------------
    # Chunking
    # -----------------------------------
    chunks = chunk_text(
        text,
        chunk_size=500,
        overlap=100
    )

    print(f"Number of Chunks: {len(chunks)}")

    # -----------------------------------
    # Embedding
    # -----------------------------------
    embeddings = create_embeddings(chunks)

    print(f"Embedding Shape: {embeddings.shape}")

    # -----------------------------------
    # Vector Database
    # -----------------------------------
    dimension = embeddings.shape[1]

    db = VectorDB(dimension)

    db.add(embeddings, chunks)

    print("Embeddings stored successfully.")

    # -----------------------------
    # Save Vector Database
    # -----------------------------

    db.save(
        "storage/faiss.index",
        "storage/chunks.json"
    )

    print()

    print("Vector Database Saved.")
    # -----------------------------------
    # Semantic Search
    # -----------------------------------
    query = "شاتر چیست؟"
    print(f"\nQuery: {query}")

    query_embedding = create_query_embedding(query)

    results = db.search(
        query_embedding,
        k=3
    )

    print("\n" + "=" * 60)
    print("Search Results")
    print("=" * 60)

    for i, chunk in enumerate(results, start=1):

        print(f"\nResult {i}")
        print("-" * 30)
        print(chunk)