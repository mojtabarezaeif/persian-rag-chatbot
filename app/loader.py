import pymupdf


def load_pdf(path: str) -> str:
    """
    Load a PDF file and extract all text.

    Args:
        path: Path to PDF file.

    Returns:
        Extracted text.
    """

    texts = []

    with pymupdf.open(path) as doc:
        for page in doc:
            texts.append(page.get_text())

    return "\n".join(texts)