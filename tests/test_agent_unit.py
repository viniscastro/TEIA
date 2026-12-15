"""Testes unitários do núcleo do agente (sem chamadas ao LLM)."""

import glob
from pathlib import Path

import pytest
from pydantic import BaseModel

from src import agent, config, storage, tools
from src.tools import ToolResult, ToolSpec


def test_normalize_final():
    decision = agent._normalize_decision({"thought": "ok", "final_answer": "oi"})
    assert decision == {"type": "final", "text": "oi"}


def test_normalize_action():
    decision = agent._normalize_decision(
        {"thought": "t", "action": "buscar_jogos", "action_input": {"query": "x"}}
    )
    assert decision["type"] == "action"
    assert decision["action"] == "buscar_jogos"


def test_extract_json_object_with_noise():
    obj = agent._extract_json_object('texto antes {"final_answer": "oi"} texto depois')
    assert obj["final_answer"] == "oi"


def test_validate_args_rejects_empty_list():
    _, error = tools.validate_args(tools.TOOLS["salvar_wishlist"], {"nome": "x", "app_ids": []})
    assert error


def test_validate_args_accepts_values():
    args, error = tools.validate_args(
        tools.TOOLS["calcular_orcamento"], {"app_ids": [1], "orcamento": 10}
    )
    assert error is None
    assert args.orcamento == 10


def test_budget_math():
    spec = tools.TOOLS["calcular_orcamento"]
    args, _ = tools.validate_args(spec, {"app_ids": [413150, 730], "orcamento": 20})
    result = tools.execute(spec, args)
    assert result.ok
    assert result.data["total"] == pytest.approx(8.99)
    assert result.data["cabe"] is True


def test_effect_key_is_order_independent():
    assert agent._effect_key("a", {"x": 1, "y": 2}) == agent._effect_key("a", {"y": 2, "x": 1})


def test_wishlist_path_safety(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WISHLIST_DIR", tmp_path)
    output = storage.write_wishlist(
        "../../etc/passwd", [{"app_id": 1, "name": "X", "price": 0, "tags": ["a"]}]
    )
    html_path = Path(output["html"]).resolve()
    assert tmp_path.resolve() in html_path.parents


def test_memory_window_and_summary(monkeypatch):
    import src.memory as memory_module

    monkeypatch.setattr(memory_module, "chat", lambda *a, **k: "resumo")
    mem = memory_module.ConversationMemory(window=2, summary_trigger_tokens=1)
    for index in range(6):
        mem.add_user(f"msg {index}")
    mem.maybe_summarize()
    assert len(mem.turns) == 2
    assert mem.summary == "resumo"


def test_iteration_guard(monkeypatch):
    class EmptyArgs(BaseModel):
        pass

    def ping(_args):
        return ToolResult(ok=True, data={"pong": True})

    monkeypatch.setitem(
        tools.TOOLS,
        "ping",
        ToolSpec(name="ping", description="", args_model=EmptyArgs, func=ping),
    )
    monkeypatch.setattr(
        agent, "chat", lambda *a, **k: '{"thought": "x", "action": "ping", "action_input": {}}'
    )
    monkeypatch.setattr(config, "AGENT_MAX_ITERATIONS", 3)

    session = agent.AgentSession()
    result = agent.start_agent(session, "oi")
    assert result.status == "max_steps"
    assert session.step_count == 3


def test_effect_needs_confirmation_and_writes_only_on_approval(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WISHLIST_DIR", tmp_path)
    monkeypatch.setattr(
        agent,
        "chat",
        lambda *a, **k: (
            '{"thought": "x", "action": "salvar_wishlist", '
            '"action_input": {"nome": "Teste", "app_ids": [413150]}}'
        ),
    )
    session = agent.AgentSession()
    result = agent.start_agent(session, "monte uma wishlist")
    assert result.status == "confirmation"
    assert glob.glob(str(tmp_path / "*")) == []

    cancelled = agent.confirm_agent(session, approved=False)
    assert glob.glob(str(tmp_path / "*")) == []
    assert cancelled.status in ("final", "max_steps", "confirmation")
