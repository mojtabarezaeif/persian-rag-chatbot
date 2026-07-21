def build_prompt(
    question: str,
    contexts: list[str]
) -> str:
    """
    Build the prompt for the LLM.
    """

    context_text = "\n\n".join(contexts)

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