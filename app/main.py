from fastapi import FastAPI

from app.loader import load_pdf
from app.chunker import chunk_text
from app.embeddings import create_embeddings
from app.vectordb import VectorDB
from app.schemas import (
    QuestionRequest,
    QuestionResponse
)
from app.retriever import Retriever
from app.rag import RAG


app = FastAPI(
    title="Persian RAG Chatbot",
    version="1.0.0",
    description="Persian PDF Question Answering System"
)

db = VectorDB(384)
retriever = None
rag = None


@app.get("/")
def root():
    return {
        "message": "Persian RAG Chatbot API"
    }


@app.post("/ask", response_model=QuestionResponse)
def ask(request: QuestionRequest):

    result = rag.ask(request.question)

    return QuestionResponse(
        question=result["question"],
        contexts=result["contexts"],
        answer=result["answer"]
    )


@app.on_event("startup")
def startup():

    global retriever
    global rag

    # -----------------------------
    # Load or Build Vector Database
    # -----------------------------
    if db.exists(
        "storage/faiss.index",
        "storage/chunks.json"
    ):

        db.load(
            "storage/faiss.index",
            "storage/chunks.json"
        )

        print("Vector Database Loaded.")

    else:

        print("Building Vector Database...")

        pages = load_pdf(
            "data/Report.pdf"
        )

        chunks = chunk_text(
            pages,
            chunk_size=500,
            overlap=100
        )

        print(f"Number of Chunks: {len(chunks)}")

        embeddings = create_embeddings(
            chunks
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
    # Initialize Retriever & RAG
    # -----------------------------
    retriever = Retriever(db)
    rag = RAG(retriever)


if __name__ == "__main__":

    import uvicorn

    query = "شاتر"

    query_embedding = create_query_embedding(query)

    results = db.search(query_embedding, k=10)

    for r in results:
        print("=" * 40)
        print("Page:", r["page"])
        print(r["text"][:300])
        
    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )