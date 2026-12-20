"""Laço ReAct do GameFinder Agent.

O agente decide entre chamar uma ferramenta (ação) ou responder (final).
Ações com efeito pausam o laço e exigem confirmação humana antes de executar.
Toda a trajetória é registrada em logs/agent/.
"""

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src import config
from src import tools as toolmod
from src.llm import chat
from src.memory import ConversationMemory
from src.tools import ToolResult
from src.wishlist import normalize
from src.trajectory import TrajectoryLogger

_PROMPT_CACHE: Optional[str] = None


def _base_prompt() -> str:
    global _PROMPT_CACHE
    if _PROMPT_CACHE is None:
        path = config.PROMPTS_DIR / "agent_system.txt"
        _PROMPT_CACHE = path.read_text(encoding="utf-8")
    return _PROMPT_CACHE


@dataclass
class AgentSession:
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    memory: ConversationMemory = field(default_factory=ConversationMemory)
    trajectory: List[Dict[str, Any]] = field(default_factory=list)
    logger: Optional[TrajectoryLogger] = None
    pending: Optional[Dict[str, Any]] = None
    executed_effects: set = field(default_factory=set)
    executed_calls: set = field(default_factory=set)
    successful_searches: int = 0
    # Chave da última chamada executada na mensagem atual (trava de repetição das ferramentas de wishlist).
    last_call_key: Optional[str] = None
    # Pedido de wishlist da mensagem atual ("add" | "remove" | "view" | None) e o que as ferramentas
    # da lista devolveram nesta mensagem (a resposta final é montada a partir deles).
    wishlist_intent: Optional[str] = None
    wishlist_events: List[Dict[str, Any]] = field(default_factory=list)
    # Jogos que o agente mostrou nesta sessão (mais novos primeiro); servem de dica
    # para resolver "coloque <nome> na minha wishlist".
    recent_games: List[Dict[str, Any]] = field(default_factory=list)
    step_count: int = 0
    finished: bool = False

    def __post_init__(self) -> None:
        if self.logger is None:
            self.logger = TrajectoryLogger(self.session_id)


@dataclass
class AgentRunResult:
    status: str
    final_answer: str
    pending: Optional[Dict[str, Any]]
    session: AgentSession


def _system_prompt(session: AgentSession) -> str:
    return _base_prompt().format(
        TOOLS=toolmod.describe_tools(),
        CONTEXT=session.memory.system_context() or "(sem contexto adicional)",
        MAX_ITER=config.AGENT_MAX_ITERATIONS,
    )


def _invoke(session: AgentSession) -> tuple[Optional[str], Optional[str]]:
    messages = [{"role": "system", "content": _system_prompt(session)}]
    messages += session.memory.recent_messages()
    # Modelos pequenos às vezes entram em laço de tokens repetidos e o Ollama aborta (HTTP 500).
    # Nesse caso, repete a chamada com penalidade de repetição e mais temperatura.
    tentativas = [
        (config.AGENT_TEMPERATURE, {"repeat_penalty": 1.1}),
        (max(config.AGENT_TEMPERATURE, 0.5), {"repeat_penalty": 1.3, "seed": int(time.time()) % 100000}),
        (0.8, {"repeat_penalty": 1.3, "seed": int(time.time()) % 100000 + 1}),
    ]
    erro = None
    for temperatura, opcoes in tentativas:
        try:
            raw = chat(
                messages,
                temperature=temperatura,
                json_mode=True,
                model=config.AGENT_MODEL,
                max_tokens=config.AGENT_MAX_TOKENS,
                extra_options=opcoes,
            )
            return raw, None
        except Exception as exc:
            erro = str(exc)
            if "repeat" not in erro.lower() and "aborted" not in erro.lower():
                break
    return None, erro


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    try:
        data = json.loads(text.strip())
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            return None
    return None


def _normalize_decision(obj: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(obj, dict):
        return None
    final = obj.get("final_answer") or obj.get("resposta_final")
    if final:
        return {"type": "final", "text": str(final)}
    action = obj.get("action") or obj.get("tool") or obj.get("ferramenta")
    if action:
        action_input = obj.get("action_input")
        if action_input is None:
            action_input = obj.get("args") or obj.get("argumentos") or {}
        return {
            "type": "action",
            "action": str(action),
            "input": action_input,
            "thought": str(obj.get("thought") or obj.get("pensamento") or ""),
        }
    return None


def _record(
    session: AgentSession,
    thought: str,
    action: str,
    action_input: Any,
    observation: str,
    status: str = "ok",
    duration: Optional[float] = None,
) -> None:
    step = session.step_count
    record = session.logger.log(
        step=step,
        thought=thought,
        action=action,
        action_input=action_input,
        observation=observation,
        status=status,
        duration=duration,
    )
    session.trajectory.append(record)


def _observation_text(name: str, result: ToolResult) -> str:
    if not result.ok:
        return f"ERRO na ferramenta {name}: {result.error}"
    data = result.data or {}
    if name in ("buscar_jogos", "jogos_parecidos"):
        games = data.get("jogos", [])
        if not games:
            return "Nenhum jogo encontrado para essa busca."
        lines = []
        for index, game in enumerate(games, start=1):
            lines.append(
                f"{index}. app_id={game['app_id']} | {game['name']} | "
                f"${game['price']:.2f} | {str(game['tags'])[:80]}"
            )
        extra = "\n(Filtros relaxados automaticamente por falta de resultados.)" if data.get("relaxed") else ""
        return "\n".join(lines) + extra
    return json.dumps(data, ensure_ascii=False)[:1800]


def _update_preferences(session: AgentSession, name: str, args: Any) -> None:
    values = args.model_dump()
    if name == "buscar_jogos":
        for key in ("preco_max", "plataforma", "coop", "multiplayer", "ano_min"):
            if values.get(key) is not None:
                session.memory.set_preference(key, values[key])
    elif name == "calcular_orcamento":
        session.memory.set_preference("orcamento", values.get("orcamento"))


def _effect_key(name: str, args: Dict[str, Any]) -> str:
    return name + "|" + json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)


_EFFECT_NEGATIONS = (
    "nao salve",
    "não salve",
    "sem salvar",
    "nao gere",
    "não gere",
    "apenas responda",
    "so responda",
    "só responda",
)


_WISHLIST_WORDS = re.compile(r"\b(wishlist|lista de desejos)\b")
_WISHLIST_EDIT_VERBS = re.compile(
    r"\b(coloque|coloca|adicione|adiciona|ponha|poe|bote|inclua|inclui|guarde|guarda"
    r"|tire|tira|remova|remove|retire|retira|exclua|exclui|apague|apaga)\b"
)
_EXPORT_VERBS = re.compile(r"\b(monte|monta|montar|crie|cria|criar|gere|gera|gerar|salve|salva|salvar)\b")


_WISHLIST_VIEW_CUES = re.compile(
    r"\b(mostre|mostra|liste|exiba|exibe|veja|ver|quais|o que tem|o que ha|tem na|tenho na)\b"
)


def _is_wishlist_view(text: str) -> bool:
    """True para perguntas sobre o conteúdo da lista pessoal ("o que tem na minha wishlist?")."""
    norm = normalize(text)
    return bool(
        _WISHLIST_WORDS.search(norm)
        and _WISHLIST_VIEW_CUES.search(norm)
        and not _EXPORT_VERBS.search(norm)
    )


def _is_wishlist_edit(text: str) -> bool:
    """True para pedidos de adicionar/remover jogo da lista pessoal (sem exportar arquivos)."""
    norm = normalize(text)
    return bool(
        _WISHLIST_WORDS.search(norm)
        and _WISHLIST_EDIT_VERBS.search(norm)
        and not _EXPORT_VERBS.search(norm)
    )


_REMOVE_VERBS = re.compile(r"\b(tire|tira|remova|remove|retire|retira|exclua|exclui|apague|apaga)\b")
_ADD_VERBS = re.compile(r"\b(coloque|coloca|adicione|adiciona|ponha|poe|bote|inclua|inclui|guarde|guarda)\b")
_INTENT_TOOLS = {
    "add": {"adicionar_wishlist", "listar_wishlist"},
    "remove": {"remover_wishlist", "listar_wishlist"},
    "view": {"listar_wishlist"},
    "both": {"adicionar_wishlist", "remover_wishlist", "listar_wishlist"},
}
_INTENT_REQUIRED_TOOL = {"add": "adicionar_wishlist", "remove": "remover_wishlist", "view": "listar_wishlist"}
_INTENT_VERB = {"add": "adicionar", "remove": "remover", "view": "só consultar", "both": "adicionar e remover"}


def _wishlist_intent(text: str) -> Optional[str]:
    """Classifica o pedido da mensagem: add, remove, view ou None (sem pedido claro de wishlist pessoal)."""
    if _is_wishlist_view(text):
        return "view"
    if _is_wishlist_edit(text):
        norm = normalize(text)
        adds, removes = bool(_ADD_VERBS.search(norm)), bool(_REMOVE_VERBS.search(norm))
        if adds and not removes:
            return "add"
        if removes and not adds:
            return "remove"
        if adds and removes:
            return "both"
    return None


_WEAK_STATUSES = {"ja_estava", "nao_esta_na_lista"}


def _wishlist_summary(events: List[Dict[str, Any]]) -> str:
    """Resposta final montada pelo código a partir do que as ferramentas da wishlist devolveram."""
    lines: List[str] = []
    strong_seen = set()
    last_listing: Optional[Dict[str, Any]] = None
    for event in events:
        tool, data = event["tool"], event.get("data") or {}
        if tool == "listar_wishlist":
            last_listing = data
            continue
        status = data.get("status")
        game = data.get("jogo") or {}
        key = (tool, game.get("app_id"))
        if status in _WEAK_STATUSES and key in strong_seen:
            continue  # repetição que só devolve o estado atual, depois do resultado que importa
        if status in ("adicionado", "removido"):
            strong_seen.add(key)
        name, url, query = game.get("name", ""), game.get("steam_url", ""), data.get("consulta", "")
        if status == "adicionado":
            lines.append(f"Adicionei **{name}** à sua wishlist: {url}")
        elif status == "ja_estava":
            lines.append(f"**{name}** já estava na sua wishlist: {url}")
        elif status == "removido":
            lines.append(f"Removi **{name}** da sua wishlist.")
        elif status == "nao_esta_na_lista":
            lines.append(f"“{query}” não estava na sua wishlist, então não removi nada.")
        elif status == "nao_encontrado":
            lines.append(f"Não encontrei “{query}” no catálogo. Confira o nome e tente de novo.")
        elif status == "ambiguo":
            names = "; ".join(c.get("name", "") for c in data.get("candidatos", []))
            lines.append(f"Encontrei mais de um jogo com esse nome. Qual deles você quer? {names}")
    if last_listing is not None:
        games = last_listing.get("jogos", [])
        if not games:
            lines.append("Sua wishlist está vazia.")
        else:
            total = len(games)
            lines.append(f"Sua wishlist tem {total} jogo" + ("" if total == 1 else "s") + ":")
            lines += [f"- [{g.get('name', '')}]({g.get('steam_url', '')}) — ${float(g.get('price') or 0.0):.2f}" for g in games]
    return "\n".join(lines)


def _finish_with_wishlist_summary(session: AgentSession) -> "AgentRunResult":
    answer = _wishlist_summary(session.wishlist_events)
    session.finished = True
    session.memory.add_assistant(answer)
    _record(session, "", "final_answer", "", answer[:300], "ok", 0.0)
    return AgentRunResult("final", answer, None, session)


def _remember_games(session: AgentSession, games: List[Dict[str, Any]]) -> None:
    seen = {str(game.get("app_id")) for game in games}
    older = [g for g in session.recent_games if str(g.get("app_id")) not in seen]
    session.recent_games = (list(games) + older)[:30]


def _required_effect(text: str) -> Optional[str]:
    low = (text or "").lower()
    if any(negation in low for negation in _EFFECT_NEGATIONS):
        return None
    if _is_wishlist_edit(text) or _is_wishlist_view(text):
        return None
    if "relat" in low:
        return "gerar_relatorio"
    if "wishlist" in low or "lista de desejos" in low:
        return "salvar_wishlist"
    return None


def _pending_summary(spec: toolmod.ToolSpec, args: Any) -> str:
    values = args.model_dump()
    count = len(values.get("app_ids") or [])
    return (
        f"A ferramenta '{spec.name}' será executada e gravará um arquivo no disco "
        f"com {count} jogo(s)."
    )


def _loop(session: AgentSession) -> AgentRunResult:
    memory = session.memory
    corrections = 0

    while session.step_count < config.AGENT_MAX_ITERATIONS:
        memory.maybe_summarize()
        raw, error = _invoke(session)
        if error:
            session.finished = True
            message = f"Não foi possível consultar o LLM: {error}"
            memory.add_assistant(message)
            _record(session, "", "erro_llm", "", error, "error")
            return AgentRunResult("error", message, None, session)

        obj = _extract_json_object(raw or "")
        decision = _normalize_decision(obj)

        if decision is None:
            corrections += 1
            session.step_count += 1
            observation = (
                "Sua resposta não está no formato JSON esperado. Responda APENAS com "
                '{"thought": "...", "action": "...", "action_input": {...}} ou '
                '{"thought": "...", "final_answer": "..."}.'
            )
            memory.add_observation(observation)
            _record(session, "", "<formato_invalido>", (raw or "")[:300], observation, "error")
            if corrections > config.AGENT_MAX_TOOL_RETRIES * 2:
                break
            continue

        if decision["type"] == "final":
            answer = decision["text"].strip()
            if session.wishlist_events:
                summary = _wishlist_summary(session.wishlist_events)
                # Pedido composto (buscou e mexeu na lista): mantém o texto do modelo, com o resultado real primeiro.
                answer = f"{summary}\n\n{answer}" if (session.successful_searches and answer) else summary
            session.finished = True
            memory.add_assistant(answer)
            _record(session, (obj or {}).get("thought", ""), "final_answer", "", answer[:300], "ok", 0.0)
            return AgentRunResult("final", answer, None, session)

        name = decision["action"]
        spec = toolmod.TOOLS.get(name)

        if spec is None:
            observation = (
                f"Ferramenta '{name}' não existe. Ferramentas válidas: "
                f"{', '.join(toolmod.TOOLS)}."
            )
            memory.add_observation(observation)
            _record(session, decision.get("thought", ""), name, decision.get("input"), observation, "error")
            continue

        args_obj, validation_error = toolmod.validate_args(spec, decision.get("input"))
        if validation_error:
            observation = f"Argumentos inválidos para '{name}': {validation_error}"
            memory.add_observation(observation)
            _record(session, decision.get("thought", ""), name, decision.get("input"), observation, "error")
            continue

        if name in toolmod.STATEFUL_TOOLS:
            # Sem pedido explícito de mexer na lista (ex.: "me sugira um jogo"), só consultar é permitido.
            allowed = _INTENT_TOOLS.get(session.wishlist_intent or "", _INTENT_TOOLS["view"])
            if name not in allowed:
                session.step_count += 1
                verb = _INTENT_VERB.get(session.wishlist_intent or "", "apenas consultar")
                observation = (
                    f"O usuário não pediu para alterar a wishlist nesta mensagem (pedido: {verb}). "
                    f"NÃO use '{name}': só adicione ou remova quando ele pedir, e só o jogo que ele nomear. "
                    "Finalize com final_answer."
                )
                memory.add_observation(observation)
                _record(session, decision.get("thought", ""), name, args_obj.model_dump(), observation, "bloqueada")
                if session.wishlist_events:
                    return _finish_with_wishlist_summary(session)
                continue

        call_key = _effect_key(name, args_obj.model_dump())
        if name in toolmod.STATEFUL_TOOLS:
            # O estado da lista muda entre as chamadas: só a repetição idêntica e imediata é loop do modelo.
            is_duplicate = call_key == session.last_call_key
        else:
            is_duplicate = call_key in session.executed_calls
        if is_duplicate:
            observation = (
                f"A ferramenta '{name}' com esses argumentos JÁ foi executada com sucesso. "
                "Use o resultado anterior e avance; não a repita."
            )
            memory.add_observation(observation)
            _record(session, decision.get("thought", ""), name, args_obj.model_dump(), observation, "duplicada")
            if name in toolmod.STATEFUL_TOOLS:
                # O modelo repetiu a chamada: encerra a vez com o que as ferramentas realmente fizeram.
                session.step_count += 1
                if session.wishlist_events:
                    return _finish_with_wishlist_summary(session)
            continue
        if name == "buscar_jogos" and session.successful_searches >= 2:
            observation = (
                "Limite de 2 buscas atingido. Use os candidatos já obtidos e avance: "
                "calcular_orcamento (se houver orçamento) e depois salvar_wishlist ou gerar_relatorio."
            )
            memory.add_observation(observation)
            _record(session, decision.get("thought", ""), name, args_obj.model_dump(), observation, "limite_buscas")
            continue

        session.step_count += 1

        if spec.requires_confirmation:
            session.pending = {
                "tool": name,
                "args": args_obj.model_dump(),
                "summary": _pending_summary(spec, args_obj),
                "key": call_key,
            }
            _record(
                session,
                decision.get("thought", ""),
                name,
                args_obj.model_dump(),
                "Aguardando confirmação humana.",
                "pending",
            )
            return AgentRunResult("confirmation", "", session.pending, session)

        started = time.time()
        result = toolmod.execute(spec, args_obj, context={"recent_games": session.recent_games})
        duration = time.time() - started
        if result.ok:
            session.executed_calls.add(call_key)
            session.last_call_key = call_key
            if name in toolmod.STATEFUL_TOOLS:
                session.wishlist_events.append({"tool": name, "data": result.data})
            if name == "buscar_jogos":
                session.successful_searches += 1
            if name in ("buscar_jogos", "jogos_parecidos"):
                _remember_games(session, list((result.data or {}).get("jogos", [])))
        observation = _observation_text(name, result)
        memory.add_observation(observation)
        _update_preferences(session, name, args_obj)
        _record(
            session,
            decision.get("thought", ""),
            name,
            args_obj.model_dump(),
            observation,
            "ok" if result.ok else "error",
            duration,
        )

    answer = (
        "Atingi o limite de passos sem concluir a solicitação. "
        "Tente reformular o pedido ou informar mais detalhes (orçamento, plataforma, gêneros)."
    )
    session.finished = True
    memory.add_assistant(answer)
    _record(session, "", "<limite_de_passos>", "", answer, "max_steps")
    return AgentRunResult("max_steps", answer, None, session)


def start_agent(session: AgentSession, user_message: str) -> AgentRunResult:
    if session.pending:
        return AgentRunResult(
            "confirmation",
            "Há uma ação pendente de confirmação. Confirme ou cancele antes de continuar.",
            session.pending,
            session,
        )
    session.finished = False
    session.step_count = 0
    session.successful_searches = 0
    session.last_call_key = None
    session.wishlist_events = []
    session.wishlist_intent = _wishlist_intent(user_message)
    session.memory.add_user(user_message)
    result = _loop(session)

    needed = _INTENT_REQUIRED_TOOL.get(session.wishlist_intent or "")
    if result.status == "final" and needed and not session.wishlist_events and not session.pending:
        session.memory.add_observation(
            f"O usuário pediu uma ação na wishlist, mas você ainda não chamou '{needed}'. "
            "Chame a ferramenta agora (passe o nome do jogo) antes de responder."
        )
        result = _loop(session)

    required = _required_effect(user_message)
    if result.status == "final" and required and not session.pending:
        executed = any(
            record.get("action") == required and record.get("status") == "ok"
            for record in session.trajectory
        )
        if not executed:
            session.memory.add_observation(
                f"O usuário pediu '{required}', mas você ainda não executou essa ação. "
                "Se necessário, use buscar_jogos e então chame a ferramenta "
                f"'{required}' (o sistema pedirá confirmação). Não peça permissão e "
                "não finalize antes de chamar a ferramenta."
            )
            result = _loop(session)
    return result


def confirm_agent(session: AgentSession, approved: bool) -> AgentRunResult:
    pending = session.pending
    if not pending:
        return AgentRunResult("error", "Não há ação pendente.", None, session)

    spec = toolmod.TOOLS.get(pending["tool"])
    if spec is None:
        session.pending = None
        return AgentRunResult("error", "Ferramenta pendente inválida.", None, session)

    args_obj = spec.args_model.model_validate(pending["args"])

    if approved:
        started = time.time()
        result = toolmod.execute(spec, args_obj)
        duration = time.time() - started
        observation = _observation_text(pending["tool"], result)
        status = "ok" if result.ok else "error"
        if result.ok:
            session.executed_effects.add(
                pending.get("key") or _effect_key(pending["tool"], pending["args"])
            )
            session.executed_calls.add(
                pending.get("key") or _effect_key(pending["tool"], pending["args"])
            )
            observation = (
                "AÇÃO JÁ EXECUTADA COM SUCESSO. Não chame esta ferramenta novamente. "
                "Informe o usuário e finalize com final_answer.\nResultado: " + observation
            )
    else:
        duration = 0.0
        result = ToolResult(ok=False, error="recusado pelo usuário")
        observation = (
            f"O usuário RECUSOU a ação '{pending['tool']}'. Nenhum arquivo foi gravado. "
            "Ofereça uma alternativa."
        )
        status = "rejected"

    session.memory.add_observation(observation)
    _record(session, "", pending["tool"], pending["args"], observation, status, duration)
    session.pending = None

    if session.step_count >= config.AGENT_MAX_ITERATIONS:
        answer = "Limite de passos atingido após a confirmação."
        session.finished = True
        return AgentRunResult("max_steps", answer, None, session)

    return _loop(session)


def trajectory_dataframe(session: Optional[AgentSession]):
    import pandas as pd

    columns = ["Passo", "Pensamento", "Ferramenta", "Argumentos", "Resultado", "Status", "Tempo(s)"]
    if session is None or not session.trajectory:
        return pd.DataFrame(columns=columns)

    rows = []
    for record in session.trajectory:
        action_input = record.get("action_input")
        rows.append(
            {
                "Passo": record.get("step"),
                "Pensamento": str(record.get("thought", ""))[:160],
                "Ferramenta": record.get("action"),
                "Argumentos": (
                    json.dumps(action_input, ensure_ascii=False)[:200]
                    if isinstance(action_input, (dict, list))
                    else str(action_input)[:200]
                ),
                "Resultado": str(record.get("observation", ""))[:240],
                "Status": record.get("status"),
                "Tempo(s)": record.get("duration"),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def pending_markdown(session: Optional[AgentSession]) -> str:
    if session is None or not session.pending:
        return ""
    pending = session.pending
    args = json.dumps(pending["args"], ensure_ascii=False, indent=2)
    return (
        f"**Ação pendente de confirmação:** `{pending['tool']}`\n\n"
        f"{pending.get('summary', '')}\n\n```json\n{args}\n```"
    )


def status_text(session: Optional[AgentSession]) -> str:
    if session is None:
        return "Sessão não iniciada."
    return (
        f"Passos: {session.step_count}/{config.AGENT_MAX_ITERATIONS} | "
        f"Pendente: {'sim' if session.pending else 'não'} | "
        f"Finalizado: {'sim' if session.finished else 'não'} | "
        f"Sessão: {session.session_id}"
    )
