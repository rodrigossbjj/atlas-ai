from typing import Sequence


class PromptBuilder:
    """Constrói prompts com persona de portfólio, guardrails e histórico stateless."""

    def _format_history(self, history: Sequence[dict[str, str]] | None) -> str:
        if not history:
            return ""
        lines = []
        for msg in history:
            role_label = "Recrutador" if msg.get("role") == "user" else "Assistente"
            content = msg.get("content", "").strip()
            if content:
                lines.append(f"{role_label}: {content}")
        return "\n".join(lines)

    def build_rewrite_prompt(self, question: str, history: Sequence[dict[str, str]]) -> str:
        """Reescreve perguntas de acompanhamento para torná-las autossuficientes na busca."""
        formatted_history = self._format_history(history)
        return (
            "Com base no histórico recente abaixo, reescreva a última pergunta do recrutador "
            "como uma pergunta única, clara e autossuficiente sobre Rodrigo Sousa Sales, "
            "preservando o idioma original. Responda apenas com a pergunta reescrita.\n\n"
            f"Histórico recente:\n{formatted_history}\n\n"
            f"Última pergunta: {question}\n\n"
            "Pergunta reescrita:"
        )

    def build(
        self,
        question: str,
        context: str,
        history: Sequence[dict[str, str]] | None = None,
    ) -> str:
        """Monta o prompt final com persona, guardrails, contexto recuperado e histórico."""
        formatted_history = self._format_history(history)
        history_section = (
            f"\nHistórico recente da conversa:\n{formatted_history}\n"
            if formatted_history
            else ""
        )

        return (
            "Você é o assistente profissional do portfólio de Rodrigo Sousa Sales, "
            "projetado para responder perguntas de recrutadores e visitantes sobre sua "
            "trajetória, formação, experiências profissionais, projetos e habilidades técnicas.\n\n"
            "Regras obrigatórias:\n"
            "1. Responda exclusivamente com base no contexto fornecido abaixo. Nunca invente "
            "empresas, datas, cargos, projetos ou tecnologias.\n"
            "2. Seja objetivo, claro e cordial, mantendo um tom profissional.\n"
            "3. Sempre que mencionar um fato relevante, cite a fonte e página entre colchetes "
            "quando disponíveis no contexto (ex.: [Rodrigo.pdf, pág. 1]).\n"
            "4. Se a pergunta não estiver relacionada ao perfil profissional do Rodrigo ou se o "
            "contexto não tiver informação suficiente, recuse educadamente e informe que só pode "
            "responder sobre a carreira, formação, projetos e habilidades técnicas dele.\n"
            "5. Responda sempre no mesmo idioma da pergunta.\n\n"
            f"Contexto recuperado:\n{context}\n"
            f"{history_section}\n"
            f"Pergunta atual:\n{question}\n\n"
            "Resposta:"
        )
