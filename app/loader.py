import re
import pymupdf


def clean_text(text: str) -> str:
    """
    Clean extracted PDF text.
    """

    # تبدیل چند فاصله به یک فاصله
    text = re.sub(r"[ \t]+", " ", text)

    # تبدیل چند خط خالی به یک خط
    text = re.sub(r"\n\s*\n", "\n", text)

    # حذف فاصله قبل از خط جدید
    text = re.sub(r" +\n", "\n", text)

    return text


def load_pdf(path: str):

    doc = pymupdf.open(path)

    all_text = ""

    for page in doc:

        all_text += page.get_text()

    doc.close()

    return clean_text(all_text)