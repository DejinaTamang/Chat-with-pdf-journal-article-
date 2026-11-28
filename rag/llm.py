"""Groq chat completions. Groq's API is OpenAI-compatible and has a free tier."""
from __future__ import annotations

import os

from . import config


class GroqLLM:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")
        from groq import Groq  # imported here so tests don't need the package
        self.client = Groq(api_key=key)
        self.model = model or config.GROQ_MODEL

    def complete(self, system: str, user: str, max_tokens: int = 800, temperature: float = 0.2) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.choices[0].message.content.strip()
