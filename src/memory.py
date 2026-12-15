"""Memória de curto prazo do agente.

Estratégia: janela deslizante (últimas N mensagens) combinada com sumarização
das mensagens mais antigas. Restrições importantes do usuário (orçamento,
plataforma) são guardadas em um dicionário de preferências que não é resumido.
"""

import json
from typing import Any, Dict, List, Optional

from src import config
from src.llm import chat
from src.tokens import count_tokens


class ConversationMemory:
    """Mantém o histórico recente e um resumo do histórico mais antigo."""

    def __init__(
        self,
        window: Optional[int] = None,
        summary_trigger_tokens: Optional[int] = None,
        model: Optional[str] = None,
    ) -> None:
        self.window = window or config.AGENT_MEMORY_WINDOW
        self.summary_trigger_tokens = summary_trigger_tokens or config.AGENT_SUMMARY_TRIGGER_TOKENS
        self.model = model
        self.turns: List[Dict[str, str]] = []
        self.summary: str = ""
        self.preferences: Dict[str, Any] = {}

    def add_user(self, content: str) -> None:
        self.turns.append({"role": "user", "content": str(content)})

    def add_assistant(self, content: str) -> None:
        self.turns.append({"role": "assistant", "content": str(content)})

    def add_observation(self, content: str) -> None:
        self.turns.append({"role": "user", "content": f"[Observação de ferramenta] {content}"})

    def set_preference(self, key: str, value: Any) -> None:
        if value is not None:
            self.preferences[key] = value

    def recent_messages(self) -> List[Dict[str, str]]:
        return list(self.turns[-self.window:])

    def system_context(self) -> str:
        parts = []
        if self.preferences:
            parts.append(
                "Preferências conhecidas: " + json.dumps(self.preferences, ensure_ascii=False)
            )
        if self.summary:
            parts.append("Resumo da conversa anterior: " + self.summary)
        return "\n".join(parts)

    @staticmethod
    def _render(turns: List[Dict[str, str]]) -> str:
        return "\n".join(f"{turn['role']}: {turn['content']}" for turn in turns)

    def maybe_summarize(self) -> None:
        if len(self.turns) <= self.window:
            return

        to_summarize = self.turns[: -self.window]
        recent = self.turns[-self.window:]
        text = (self.summary + "\n" if self.summary else "") + self._render(to_summarize)

        if (
            self.summary
            and count_tokens(text) <= self.summary_trigger_tokens
            and len(self.turns) <= self.window * 2
        ):
            return

        prompt = (
            "Resuma de forma objetiva a conversa abaixo, preservando orçamento, "
            "plataformas, gêneros e nomes de jogos citados. Responda em português, "
            f"em no máximo 5 linhas.\n\n{text}"
        )
        try:
            new_summary = chat(
                [{"role": "user", "content": prompt}],
                temperature=0.0,
                model=self.model,
            )
        except Exception:
            return

        self.summary = (new_summary or "").strip()[:1500]
        self.turns = recent

    def reset(self) -> None:
        self.turns = []
        self.summary = ""
        self.preferences = {}
