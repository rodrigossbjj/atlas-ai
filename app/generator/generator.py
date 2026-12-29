from dotenv import load_dotenv
from google import genai

load_dotenv()


class Generator:
    """Gera respostas em linguagem natural usando a API do Gemini."""

    def __init__(self, model: str = "gemini-helium") -> None:
        self._client = genai.Client()
        self._model = model

    def generate(self, prompt: str) -> str:
        """Envia o prompt ao modelo Gemini e retorna o texto gerado."""
        interaction = self._client.interactions.create(
            model=self._model,
            input=prompt,
            store=False,
        )
        return interaction.output_text or ""
