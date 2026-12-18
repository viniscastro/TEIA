"""Testes do agente com a wishlist pessoal (LLM simulado, sem Ollama)."""

import dataclasses
import json

import pytest

from src import agent, config, tools, wishlist


def _row(app_id, name, price=5.0, tags="Casual"):
    return {"app_id": str(app_id), "name": name, "price": price, "tags": tags}


FAKE_CATALOG = {
    str(r["app_id"]): r
    for r in [
        _row(413150, "Stardew Valley", 9.99, "Farming"),
        _row(673950, "Farm Together"),
        _row(1219350, "Farm Together 2"),
    ]
}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WISHLIST_DIR", tmp_path / "wishlists")
    monkeypatch.setattr(config, "AGENT_LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(config, "AGENT_MAX_ITERATIONS", 8)
    monkeypatch.setattr(tools, "_catalog", lambda: FAKE_CATALOG)
    # a sumarização de memória não pode chamar o Ollama de verdade
    monkeypatch.setattr("src.memory.chat", lambda *a, **k: "resumo")


def script(monkeypatch, *responses):
    """O LLM simulado devolve as respostas em ordem; acabar a lista falha o teste."""
    remaining = iter(responses)
    monkeypatch.setattr(agent, "chat", lambda *a, **k: next(remaining))


def act(name, **action_input):
    return json.dumps({"thought": "t", "action": name, "action_input": action_input})


def final(text):
    return json.dumps({"thought": "t", "final_answer": text})


@pytest.mark.parametrize(
    "text",
    [
        "coloque Stardew Valley na minha wishlist",
        "adicione Farm Together à wishlist",
        "põe Hollow Knight na lista de desejos",
        "tira Stardew Valley da minha wishlist",
        "remova Farm Together da minha lista de desejos",
        "Guarde Terraria na minha wishlist, por favor",
    ],
)
def test_is_wishlist_edit_true_for_add_and_remove_phrases(text):
    assert agent._is_wishlist_edit(text) is True
    assert agent._required_effect(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "monte uma wishlist de até R$ 25 com jogos cooperativos",
        "salve uma wishlist com esses jogos",
        "gere uma lista de desejos para mim",
        "crie uma wishlist de jogos relaxantes",
        "quais jogos você recomenda?",
    ],
)
def test_is_wishlist_edit_false_for_export_and_other_requests(text):
    assert agent._is_wishlist_edit(text) is False


def test_export_phrases_still_require_the_export_tool():
    assert agent._required_effect("monte uma wishlist de até R$ 25") == "salvar_wishlist"
    assert agent._required_effect("gere um relatório") == "gerar_relatorio"


def test_add_by_chat_runs_without_confirmation(monkeypatch):
    script(monkeypatch, act("adicionar_wishlist", jogo="Stardew Valley"), final("Adicionei Stardew Valley."))
    session = agent.AgentSession()
    result = agent.start_agent(session, "coloque Stardew Valley na minha wishlist")
    assert result.status == "final"
    assert session.pending is None
    assert [g["name"] for g in wishlist.load()] == ["Stardew Valley"]


def test_remove_by_chat_runs_without_confirmation(monkeypatch):
    wishlist.add(FAKE_CATALOG["413150"])
    script(monkeypatch, act("remover_wishlist", jogo="stardew"), final("Removi."))
    session = agent.AgentSession()
    result = agent.start_agent(session, "tire Stardew Valley da minha wishlist")
    assert result.status == "final" and session.pending is None
    assert wishlist.load() == []


def test_export_request_still_asks_confirmation(monkeypatch):
    script(monkeypatch, act("salvar_wishlist", nome="Teste", app_ids=[413150]))
    session = agent.AgentSession()
    result = agent.start_agent(session, "monte uma wishlist de até R$ 25")
    assert result.status == "confirmation"
    assert result.pending["tool"] == "salvar_wishlist"


def test_add_remove_add_same_game_in_one_session(monkeypatch):
    script(
        monkeypatch,
        act("adicionar_wishlist", jogo="Stardew Valley"),
        act("remover_wishlist", jogo="Stardew Valley"),
        act("adicionar_wishlist", jogo="Stardew Valley"),
        final("Pronto."),
    )
    session = agent.AgentSession()
    result = agent.start_agent(session, "coloque, tire e coloque de novo Stardew Valley na minha wishlist")
    assert result.status == "final"
    assert "duplicada" not in [record["status"] for record in session.trajectory]
    assert [g["name"] for g in wishlist.load()] == ["Stardew Valley"]


def test_recent_games_filled_after_search_and_used_to_resolve_next_message(monkeypatch):
    found = [{"app_id": "1219350", "name": "Farm Together 2", "price": 5.0, "tags": "Casual"}]
    fake_search = dataclasses.replace(
        tools.TOOLS["buscar_jogos"], func=lambda args: tools.ToolResult(ok=True, data={"jogos": found})
    )
    monkeypatch.setitem(tools.TOOLS, "buscar_jogos", fake_search)
    script(
        monkeypatch,
        act("buscar_jogos", query="fazenda cooperativa"),
        final("Recomendo Farm Together 2."),
        act("adicionar_wishlist", jogo="farm tog"),
        final("Adicionei."),
    )
    session = agent.AgentSession()
    agent.start_agent(session, "me recomende um jogo de fazenda")
    assert [g["app_id"] for g in session.recent_games] == ["1219350"]

    agent.start_agent(session, "coloque farm tog na minha wishlist")
    assert [g["name"] for g in wishlist.load()] == ["Farm Together 2"]


@pytest.mark.parametrize(
    "text",
    [
        "o que tem na minha wishlist?",
        "mostre minha wishlist",
        "liste os jogos da minha lista de desejos",
        "quais jogos estão na minha wishlist?",
    ],
)
def test_view_requests_do_not_force_the_export_tool(text):
    assert agent._is_wishlist_view(text) is True
    assert agent._required_effect(text) is None


def test_plain_wishlist_request_without_verbs_still_means_export():
    assert agent._is_wishlist_view("quero uma wishlist de jogos coop até R$ 25") is False
    assert agent._required_effect("quero uma wishlist de jogos coop até R$ 25") == "salvar_wishlist"


def test_consecutive_identical_stateful_call_is_blocked(monkeypatch):
    wishlist.add(FAKE_CATALOG["413150"])
    script(
        monkeypatch,
        act("remover_wishlist", jogo="stardew valley"),
        act("remover_wishlist", jogo="stardew valley"),
        final("Removi."),
    )
    session = agent.AgentSession()
    agent.start_agent(session, "tire Stardew Valley da minha wishlist")
    statuses = [(r["action"], r["status"]) for r in session.trajectory]
    assert statuses.count(("remover_wishlist", "ok")) == 1
    assert ("remover_wishlist", "duplicada") in statuses


def test_same_stateful_call_in_a_later_message_is_executed(monkeypatch):
    script(
        monkeypatch,
        act("adicionar_wishlist", jogo="Stardew Valley"),
        final("Adicionei."),
        act("adicionar_wishlist", jogo="Stardew Valley"),
        final("Já estava."),
    )
    session = agent.AgentSession()
    agent.start_agent(session, "coloque Stardew Valley na minha wishlist")
    agent.start_agent(session, "coloque Stardew Valley na minha wishlist")
    adds = [r["status"] for r in session.trajectory if r["action"] == "adicionar_wishlist"]
    assert adds == ["ok", "ok"]
    assert len(wishlist.load()) == 1


# ------------------------------------------------ travas determinísticas (modelo pequeno)

def test_intent_gate_blocks_add_during_a_remove_request(monkeypatch):
    script(
        monkeypatch,
        act("adicionar_wishlist", jogo="Farm Together"),
        final("Pronto."),
    )
    session = agent.AgentSession()
    agent.start_agent(session, "tire Hollow Knight da minha wishlist")
    assert wishlist.load() == []
    assert ("adicionar_wishlist", "bloqueada") in [(r["action"], r["status"]) for r in session.trajectory]


def test_intent_gate_blocks_remove_during_an_add_request(monkeypatch):
    wishlist.add(FAKE_CATALOG["413150"])
    script(monkeypatch, act("remover_wishlist", jogo="Stardew Valley"), final("Pronto."))
    session = agent.AgentSession()
    agent.start_agent(session, "coloque Farm Together na minha wishlist")
    assert [g["name"] for g in wishlist.load()] == ["Stardew Valley"]


@pytest.mark.parametrize(
    "tool, args",
    [("adicionar_wishlist", {"jogo": "Farm Together"}), ("remover_wishlist", {"jogo": "Stardew Valley"})],
)
def test_recommendation_request_never_edits_the_wishlist(monkeypatch, tool, args):
    wishlist.add(FAKE_CATALOG["413150"])
    script(monkeypatch, act(tool, **args), final("Sugiro Farm Together e Stardew Valley."))
    session = agent.AgentSession()
    agent.start_agent(session, "me sugira um jogo de fazenda tranquilo")
    assert [g["name"] for g in wishlist.load()] == ["Stardew Valley"]
    assert (tool, "bloqueada") in [(r["action"], r["status"]) for r in session.trajectory]


def test_recommendation_request_may_still_look_at_the_wishlist(monkeypatch):
    script(monkeypatch, act("listar_wishlist"), final("Aqui estão as sugestões."))
    session = agent.AgentSession()
    agent.start_agent(session, "me sugira um jogo de fazenda tranquilo")
    assert ("listar_wishlist", "bloqueada") not in [(r["action"], r["status"]) for r in session.trajectory]


def test_only_the_game_the_user_names_is_added_after_a_recommendation(monkeypatch):
    script(
        monkeypatch,
        act("adicionar_wishlist", jogo="Farm Together"),  # o modelo se antecipa e adiciona sozinho
        final("Sugiro Farm Together, Farm Together 2 e Stardew Valley."),
        act("adicionar_wishlist", jogo="Stardew Valley"),  # só depois do pedido explícito
        final("Pronto."),
    )
    session = agent.AgentSession()
    agent.start_agent(session, "me sugira jogos de fazenda")
    assert wishlist.load() == []
    agent.start_agent(session, "coloque Stardew Valley na minha wishlist")
    assert [g["name"] for g in wishlist.load()] == ["Stardew Valley"]


def test_final_reply_is_built_from_tool_results_not_from_model_text(monkeypatch):
    script(
        monkeypatch,
        act("adicionar_wishlist", jogo="Stardew Valley"),
        final("Stardew Valley já está na sua wishlist."),  # texto errado do modelo
    )
    session = agent.AgentSession()
    result = agent.start_agent(session, "coloque Stardew Valley na minha wishlist")
    assert result.status == "final"
    assert "Adicionei" in result.final_answer
    assert "Stardew Valley" in result.final_answer
    assert "https://store.steampowered.com/app/413150" in result.final_answer
    assert "já está" not in result.final_answer


def test_repeated_call_breaks_the_loop_with_a_correct_reply(monkeypatch):
    # só duas respostas no roteiro: uma terceira chamada ao LLM faria o teste falhar
    script(
        monkeypatch,
        act("adicionar_wishlist", jogo="Stardew Valley"),
        act("adicionar_wishlist", jogo="Stardew Valley"),
    )
    session = agent.AgentSession()
    result = agent.start_agent(session, "coloque Stardew Valley na minha wishlist")
    assert result.status == "final"
    assert "Adicionei" in result.final_answer
    assert len(wishlist.load()) == 1


def test_stale_repeat_does_not_override_the_first_outcome(monkeypatch):
    script(
        monkeypatch,
        act("adicionar_wishlist", jogo="Stardew Valley"),
        act("adicionar_wishlist", jogo="stardew valley"),  # chave diferente: executa e devolve "ja_estava"
        final("ok"),
    )
    session = agent.AgentSession()
    result = agent.start_agent(session, "coloque Stardew Valley na minha wishlist")
    assert "Adicionei" in result.final_answer
    assert "já estava" not in result.final_answer


def test_ambiguous_reply_asks_which_game(monkeypatch):
    script(monkeypatch, act("adicionar_wishlist", jogo="farm tog"), final("Adicionei!"))
    session = agent.AgentSession()
    result = agent.start_agent(session, "coloque farm tog na minha wishlist")
    assert "Farm Together" in result.final_answer and "Farm Together 2" in result.final_answer
    assert "qual" in result.final_answer.lower()
    assert wishlist.load() == []


def test_not_found_and_not_in_list_replies(monkeypatch):
    script(monkeypatch, act("adicionar_wishlist", jogo="xyzzy plugh"), final("ok"))
    result = agent.start_agent(agent.AgentSession(), "coloque xyzzy plugh na minha wishlist")
    assert "não encontrei" in result.final_answer.lower()

    script(monkeypatch, act("remover_wishlist", jogo="Stardew Valley"), final("ok"))
    result = agent.start_agent(agent.AgentSession(), "tire Stardew Valley da minha wishlist")
    assert "não estava" in result.final_answer.lower()


def test_view_reply_lists_games_with_links(monkeypatch):
    wishlist.add(FAKE_CATALOG["413150"])
    wishlist.add(FAKE_CATALOG["673950"])
    script(monkeypatch, act("listar_wishlist"), final("ok"))
    result = agent.start_agent(agent.AgentSession(), "o que tem na minha wishlist?")
    assert result.status == "final"
    assert "Stardew Valley" in result.final_answer and "Farm Together" in result.final_answer
    assert "https://store.steampowered.com/app/673950" in result.final_answer


def test_empty_wishlist_view_reply(monkeypatch):
    script(monkeypatch, act("listar_wishlist"), final("ok"))
    result = agent.start_agent(agent.AgentSession(), "mostre minha wishlist")
    assert "vazia" in result.final_answer.lower()


def test_model_that_skips_the_tool_is_pushed_to_call_it(monkeypatch):
    script(
        monkeypatch,
        final("Adicionei!"),  # disse que fez sem chamar a ferramenta
        act("adicionar_wishlist", jogo="Stardew Valley"),
        final("feito"),
    )
    session = agent.AgentSession()
    result = agent.start_agent(session, "coloque Stardew Valley na minha wishlist")
    assert [g["name"] for g in wishlist.load()] == ["Stardew Valley"]
    assert "https://store.steampowered.com/app/413150" in result.final_answer


def test_non_wishlist_turns_keep_the_model_answer(monkeypatch):
    script(monkeypatch, final("Recomendo jogos de fazenda."))
    result = agent.start_agent(agent.AgentSession(), "quais jogos você recomenda?")
    assert result.final_answer == "Recomendo jogos de fazenda."


def test_compound_request_keeps_the_model_text_and_adds_the_wishlist_summary(monkeypatch):
    found = [{"app_id": "1219350", "name": "Farm Together 2", "price": 5.0, "tags": "Casual"}]
    fake_search = dataclasses.replace(
        tools.TOOLS["buscar_jogos"], func=lambda args: tools.ToolResult(ok=True, data={"jogos": found})
    )
    monkeypatch.setitem(tools.TOOLS, "buscar_jogos", fake_search)
    script(
        monkeypatch,
        act("buscar_jogos", query="fazenda"),
        act("adicionar_wishlist", jogo="Farm Together 2"),
        final("Recomendo Farm Together 2, um jogo de fazenda cooperativo."),
    )
    result = agent.start_agent(agent.AgentSession(), "me recomende um jogo de fazenda e coloque na minha wishlist")
    assert "Recomendo Farm Together 2" in result.final_answer  # a recomendação não se perde
    assert "Adicionei" in result.final_answer
    assert "https://store.steampowered.com/app/1219350" in result.final_answer
