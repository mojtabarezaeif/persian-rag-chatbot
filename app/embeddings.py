from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)


def create_embeddings(chunks: list[str]):
    """
    Convert text chunks to vector embeddings.

    Args:
        chunks: List of text chunks.

    Returns:
        Numpy array of embeddings.
    """

    embeddings = model.encode(
        chunks,
        show_progress_bar=True
    )

    return embeddings

def create_query_embedding(query: str):

    embedding = model.encode([query])

    return embedding