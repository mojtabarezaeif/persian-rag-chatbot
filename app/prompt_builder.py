def build_prompt(
    question: str,
    contexts: list[dict]
) -> str:

    # ابتدا مقدار اولیه
    context_text = ""

    # ساخت متن Contextها
    for item in contexts:

        context_text += (
            f"[Page {item['page']}]\n"
            f"{item['text']}\n\n"
        )

    prompt = f"""
شما یک دستیار هوش مصنوعی هستید.

فقط بر اساس اطلاعات موجود در متن زیر پاسخ بده.

اگر پاسخ سؤال داخل متن وجود ندارد، فقط بنویس:

«اطلاعات کافی در سند وجود ندارد.»

======================
متن:

{context_text}

======================

سؤال:

{question}

======================

پاسخ:
"""

    return prompt