from fastapi import FastAPI

from app.loader import load_pdf
from app.chunker import chunk_text
from app.embeddings import create_embeddings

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

    text = load_pdf("data/Report.pdf")

    chunks = chunk_text(text)

    print(f"Number of Chunks: {len(chunks)}")

    embeddings = create_embeddings(chunks)

    print(f"Embedding Shape: {embeddings.shape}")