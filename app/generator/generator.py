import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from app.utils.retry import retry_call

load_dotenv()


class Generator:
    """Gera respostas em linguagem natural usando a API do Gemini."""

    def __init__(
        self,
        model: str = "gemini-helium",
        timeout_ms: int | None = None,
        max_retries: int | None = None,
    ) -> None:
        resolved_timeout = (
            timeout_ms
            if timeout_ms is not None
            else int(float(os.getenv("REQUEST_TIMEOUT_SECONDS", "30")) * 1000)
        )
        self._max_retries = (
            max_retries
            if max_retries is not None
            else int(os.getenv("GEMINI_MAX_RETRIES", "2"))
        )
        self._client = genai.Client(
            http_options=types.HttpOptions(timeout=resolved_timeout)
        )
        self._model = model

    def generate(self, prompt: str) -> str:
        """Envia o prompt ao modelo Gemini e retorna o texto gerado."""
        interaction = retry_call(
            lambda: self._client.interactions.create(
                model=self._model,
                input=prompt,
                store=False,
            ),
            max_retries=self._max_retries,
        )
        return interaction.output_text or ""
