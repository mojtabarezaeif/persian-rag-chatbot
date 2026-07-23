from typing import List


def chunk_text(
    pages: List[dict],
    chunk_size: int = 500,
    overlap: int = 100
):

    chunks = []

    for page in pages:

        text = page["text"]
        page_number = page["page"]

        text = text.strip()

        if len(text) < 80:
            continue

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunks.append(
                {
                    "text": text[start:end],
                    "page": page_number
                }
            )

            start += chunk_size - overlap

    return chunks