import re
import pymupdf


def clean_text(text: str):

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n", "\n", text)
    text = re.sub(r" +\n", "\n", text)

    return text


def load_pdf(path: str):

    doc = pymupdf.open(path)

    pages = []

    for page_number, page in enumerate(doc, start=1):

        text = clean_text(page.get_text())

        pages.append(
            {
                "page": page_number,
                "text": text
            }
        )

    doc.close()

    return pages