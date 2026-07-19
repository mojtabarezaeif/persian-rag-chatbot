from fastapi import FastAPI

from app.loader import load_pdf
from app.chunker import chunk_text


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

    print(f"Number of Chunks : {len(chunks)}")

    print()

    print(f"Length of first chunk : {len(chunks[0])}")

    print()

    print(chunks[0])