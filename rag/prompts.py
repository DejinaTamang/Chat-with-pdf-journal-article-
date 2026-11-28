"""Prompts. The model must answer only from numbered passages and cite them."""

SYSTEM = (
    "You answer questions using ONLY the numbered context passages provided. "
    "After each claim, cite the supporting passage(s) inline, like [1] or [2][3]. "
    "If the passages do not contain the answer, say so plainly. Never invent sources."
)


def user_prompt(question: str, context: str) -> str:
    return f"Context passages:\n\n{context}\n\nQuestion: {question}\n\nAnswer with inline citations."
