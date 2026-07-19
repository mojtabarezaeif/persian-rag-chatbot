from fastapi import FastAPI

from app.loader import load_pdf
from app.chunker import chunk_text
from app.embeddings import create_embeddings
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

    # -----------------------------
    # Load PDF
    # -----------------------------
    text = load_pdf("data/Report.pdf")

    # -----------------------------
    # Chunking
    # -----------------------------
    chunks = chunk_text(text)

    print(f"Number of Chunks: {len(chunks)}")

    # -----------------------------
    # Embedding
    # -----------------------------
    embeddings = create_embeddings(chunks)

    print(f"Embedding Shape: {embeddings.shape}")

    # -----------------------------
    # Vector Database
    # -----------------------------
    dimension = embeddings.shape[1]

    db = VectorDB(dimension)

    db.add(embeddings)

    print("Embeddings stored successfully.")