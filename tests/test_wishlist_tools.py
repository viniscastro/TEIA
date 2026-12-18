"""Testes das ferramentas do agente para a wishlist pessoal."""

import pytest

from src import config, tools, wishlist


def _row(app_id, name, price=5.0, tags="Casual"):
    return {"app_id": str(app_id), "name": name, "price": price, "tags": tags}


FAKE_CATALOG = {
    str(r["app_id"]): r
    for r in [
        _row(413150, "Stardew Valley", 9.99, "Farming, Relaxing"),
        _row(673950, "Farm Together"),
        _row(1219350, "Farm Together 2"),
        _row(367520, "Hollow Knight", 14.99, "Metroidvania"),
    ]
}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WISHLIST_DIR", tmp_path)
    monkeypatch.setattr(tools, "_catalog", lambda: FAKE_CATALOG)


def run(name, context=None, **kwargs):
    spec = tools.TOOLS[name]
    args, error = tools.validate_args(spec, kwargs)
    assert error is None, error
    return tools.execute(spec, args, context)


def test_adicionar_by_name_adds_with_steam_link():
    result = run("adicionar_wishlist", jogo="stardew valley")
    assert result.ok
    assert result.data["status"] == "adicionado"
    assert result.data["jogo"]["name"] == "Stardew Valley"
    assert result.data["jogo"]["steam_url"] == "https://store.steampowered.com/app/413150"
    assert [g["app_id"] for g in wishlist.load()] == ["413150"]


def test_adicionar_twice_reports_ja_estava():
    run("adicionar_wishlist", jogo="stardew valley")
    result = run("adicionar_wishlist", jogo="Stardew Valley")
    assert result.ok and result.data["status"] == "ja_estava"
    assert len(wishlist.load()) == 1


def test_adicionar_ambiguous_does_not_write():
    result = run("adicionar_wishlist", jogo="farm tog")
    assert result.ok
    assert result.data["status"] == "ambiguo"
    assert {c["app_id"] for c in result.data["candidatos"]} >= {"673950", "1219350"}
    assert wishlist.load() == []


def test_adicionar_not_found():
    result = run("adicionar_wishlist", jogo="xyzzy plugh")
    assert result.ok and result.data["status"] == "nao_encontrado"
    assert wishlist.load() == []


def test_adicionar_uses_recent_games_hint():
    context = {"recent_games": [{"app_id": "1219350", "name": "Farm Together 2"}]}
    result = run("adicionar_wishlist", context=context, jogo="farm tog")
    assert result.data["status"] == "adicionado"
    assert result.data["jogo"]["name"] == "Farm Together 2"


def test_remover_existing():
    run("adicionar_wishlist", jogo="hollow knight")
    result = run("remover_wishlist", jogo="hollow knight")
    assert result.ok and result.data["status"] == "removido"
    assert result.data["jogo"]["name"] == "Hollow Knight"
    assert wishlist.load() == []


def test_remover_not_in_list_and_empty_list():
    assert run("remover_wishlist", jogo="hollow knight").data["status"] == "nao_esta_na_lista"
    run("adicionar_wishlist", jogo="stardew valley")
    assert run("remover_wishlist", jogo="hollow knight").data["status"] == "nao_esta_na_lista"
    assert len(wishlist.load()) == 1


def test_remover_ambiguous_inside_wishlist():
    run("adicionar_wishlist", jogo="farm together")
    run("adicionar_wishlist", jogo="farm together 2")
    result = run("remover_wishlist", jogo="farm tog")
    assert result.data["status"] == "ambiguo"
    assert len(wishlist.load()) == 2


def test_listar_empty_and_filled():
    empty = run("listar_wishlist")
    assert empty.ok and empty.data["quantidade"] == 0 and empty.data["jogos"] == []
    run("adicionar_wishlist", jogo="stardew valley")
    filled = run("listar_wishlist")
    assert filled.data["quantidade"] == 1
    assert filled.data["jogos"][0]["name"] == "Stardew Valley"
    assert filled.data["jogos"][0]["steam_url"].endswith("/app/413150")


def test_new_tools_do_not_require_confirmation():
    names = {"adicionar_wishlist", "remover_wishlist", "listar_wishlist"}
    assert names <= set(tools.TOOLS)
    assert names == set(tools.STATEFUL_TOOLS)
    for name in names:
        assert tools.TOOLS[name].requires_confirmation is False
    assert tools.TOOLS["salvar_wishlist"].requires_confirmation is True


def test_validate_args_rejects_empty_name():
    _, error = tools.validate_args(tools.TOOLS["adicionar_wishlist"], {"jogo": ""})
    assert error


def test_describe_tools_lists_new_tools():
    text = tools.describe_tools()
    assert "adicionar_wishlist" in text and "remover_wishlist" in text and "listar_wishlist" in text


@pytest.mark.parametrize(
    "raw",
    [
        {"jogo: ": "Farm Together"},
        {" jogo": "Farm Together"},
        {"nome": "Farm Together"},
        {"game": "Farm Together"},
        {"jogo": "Farm Together", "plataforma": "pc"},
    ],
)
def test_wishlist_args_tolerate_small_model_glitches(raw):
    args, error = tools.validate_args(tools.TOOLS["adicionar_wishlist"], raw)
    assert error is None, error
    assert args.jogo == "Farm Together"


def test_wishlist_args_accept_numeric_app_id():
    args, error = tools.validate_args(tools.TOOLS["remover_wishlist"], {"app_id": 673950})
    assert error is None and args.jogo == "673950"


def test_validation_error_names_the_expected_fields():
    _, error = tools.validate_args(tools.TOOLS["adicionar_wishlist"], {"jogo: ": ""})
    assert error and "jogo" in error
    assert "Campos esperados" in error
