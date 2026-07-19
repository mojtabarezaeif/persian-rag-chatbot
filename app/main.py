from fastapi import FastAPI

app = FastAPI(
    title="Persian RAG Chatbot",
    description="A Retrieval-Augmented Generation (RAG) system for answering questions from Persian PDF documents.",
    version="1.0.0"
)

@app.get("/", tags=["Home"])
def home():
    return {
        "message": "Persian RAG Chatbot API"
    }