"""Testes do armazenamento e da resolução da wishlist pessoal."""

import glob
import json

import pytest

from src import config, wishlist


@pytest.fixture(autouse=True)
def wishlist_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WISHLIST_DIR", tmp_path)
    return tmp_path


STARDEW = {"app_id": 413150, "name": "Stardew Valley", "price": 9.99, "tags": "Farming, Relaxing"}


def test_load_empty_when_file_missing():
    assert wishlist.load() == []


def test_add_persists_and_sets_link():
    assert wishlist.add(dict(STARDEW)) == "added"
    items = wishlist.load()
    assert len(items) == 1
    assert items[0]["app_id"] == "413150"
    assert items[0]["steam_url"] == "https://store.steampowered.com/app/413150"
    assert items[0]["added_at"]


def test_add_twice_returns_already_and_keeps_one():
    wishlist.add(dict(STARDEW))
    assert wishlist.add(dict(STARDEW)) == "already"
    assert len(wishlist.load()) == 1


def test_contains_reflects_state():
    assert wishlist.contains("413150") is False
    wishlist.add(dict(STARDEW))
    assert wishlist.contains("413150") is True
    assert wishlist.contains(413150) is True


def test_remove_existing_true_missing_false():
    wishlist.add(dict(STARDEW))
    assert wishlist.remove("413150") is True
    assert wishlist.load() == []
    assert wishlist.remove("413150") is False


def test_remove_on_empty_list_is_false():
    assert wishlist.remove("999") is False


def test_corrupt_file_is_renamed_and_list_starts_empty(wishlist_dir):
    path = wishlist.wishlist_path()
    path.write_text("{quebrado", encoding="utf-8")
    assert wishlist.load() == []
    backups = glob.glob(str(wishlist_dir / "minha_wishlist.json.corrompido-*"))
    assert len(backups) == 1
    assert open(backups[0], encoding="utf-8").read() == "{quebrado"
    # a lista continua utilizável depois da recuperação
    assert wishlist.add(dict(STARDEW)) == "added"
    assert json.loads(path.read_text(encoding="utf-8"))["versao"] == 1


# ---------------------------------------------------------------- resolução

def _row(app_id, name, price=5.0, tags="Casual"):
    return {"app_id": str(app_id), "name": name, "price": price, "tags": tags}


CATALOG = {
    str(r["app_id"]): r
    for r in [
        _row(413150, "Stardew Valley", 9.99, "Farming, Relaxing"),
        _row(673950, "Farm Together"),
        _row(1219350, "Farm Together 2"),
        _row(292030, "The Witcher 3: Wild Hunt", 29.99, "RPG"),
        _row(367520, "Hollow Knight", 14.99, "Metroidvania"),
        _row(1030300, "Hollow Knight: Silksong", 19.99, "Metroidvania"),
    ]
}


def test_resolve_by_numeric_id():
    res = wishlist.resolve_game("413150", CATALOG)
    assert res.status == "found"
    assert res.game["app_id"] == "413150"


def test_resolve_exact_name_ignores_case_accent_punctuation():
    res = wishlist.resolve_game("the witcher 3 wild hunt", CATALOG)
    assert res.status == "found"
    assert res.game["app_id"] == "292030"
    assert wishlist.normalize("Pokémon: Ação!") == "pokemon acao"


def test_resolve_partial_name():
    res = wishlist.resolve_game("witcher 3", CATALOG)
    assert res.status == "found" and res.game["app_id"] == "292030"
    res = wishlist.resolve_game("stardew", CATALOG)
    assert res.status == "found" and res.game["app_id"] == "413150"


def test_resolve_exact_wins_over_longer_names():
    res = wishlist.resolve_game("hollow knight", CATALOG)
    assert res.status == "found" and res.game["app_id"] == "367520"
    res = wishlist.resolve_game("farm together", CATALOG)
    assert res.status == "found" and res.game["app_id"] == "673950"


def test_resolve_tolerates_small_typo():
    res = wishlist.resolve_game("stardew vally", CATALOG)
    assert res.status == "found" and res.game["app_id"] == "413150"


def test_resolve_ambiguous_returns_candidates_and_no_game():
    res = wishlist.resolve_game("farm tog", CATALOG)
    assert res.status == "ambiguous"
    assert res.game is None
    ids = {c["app_id"] for c in res.candidates}
    assert {"673950", "1219350"} <= ids
    assert len(res.candidates) <= 5


def test_resolve_not_found():
    res = wishlist.resolve_game("xyzzy plugh", CATALOG)
    assert res.status == "not_found"
    assert res.game is None and res.candidates == []


def test_hints_break_ties():
    hints = [{"app_id": "1219350", "name": "Farm Together 2"}]
    res = wishlist.resolve_game("farm tog", CATALOG, hints=hints)
    assert res.status == "found" and res.game["app_id"] == "1219350"


def test_resolve_in_wishlist_only_considers_listed_games():
    wishlist.add(dict(STARDEW))
    assert wishlist.resolve_in_wishlist("farm together").status == "not_found"
    res = wishlist.resolve_in_wishlist("stardew")
    assert res.status == "found" and res.game["app_id"] == "413150"


def test_resolve_in_empty_wishlist_is_not_found():
    assert wishlist.resolve_in_wishlist("qualquer coisa").status == "not_found"


def test_search_catalog_limit_and_order():
    found = wishlist.search_catalog("farm", CATALOG, limit=2)
    assert len(found) == 2
    assert {g["app_id"] for g in found} == {"673950", "1219350"}
    assert wishlist.search_catalog("", CATALOG) == []
    assert wishlist.search_catalog("xyzzy plugh", CATALOG) == []


# ---------------------------------------------------------------- HTML da lista

def _item(app_id, name, price=9.99, tags="Farming, Relaxing"):
    return {
        "app_id": str(app_id),
        "name": name,
        "price": price,
        "tags": tags,
        "steam_url": f"https://store.steampowered.com/app/{app_id}",
        "added_at": "2026-12-18T10:30:00",
    }


def test_render_html_empty_message():
    html_out = wishlist.render_html([])
    assert "vazia" in html_out.lower()


def test_render_html_has_steam_link_and_escapes_name():
    html_out = wishlist.render_html([_item(413150, "<script>alert(1)</script>", tags="<b>x</b>")])
    assert "<script>" not in html_out
    assert "&lt;script&gt;" in html_out
    assert "<b>x</b>" not in html_out
    assert "href='https://store.steampowered.com/app/413150'" in html_out
    assert "target='_blank'" in html_out
    assert "$9.99" in html_out
    assert "2026-12-18" in html_out


def test_render_html_shows_count_singular_and_plural():
    assert "1 jogo" in wishlist.render_html([_item(1, "A")])
    assert "1 jogos" not in wishlist.render_html([_item(1, "A")])
    assert "2 jogos" in wishlist.render_html([_item(1, "A"), _item(2, "B")])


def test_choices_for_builds_label_value_pairs():
    choices = wishlist.choices_for([_item(413150, "Stardew Valley", price=9.99)])
    assert choices == [("Stardew Valley ($9.99)", "413150")]
    assert wishlist.choices_for([]) == []


def test_search_index_cache_is_swapped_atomically():
    """O cache guarda (fonte, entradas) numa única atribuição: outra thread nunca vê as duas metades de catálogos diferentes."""
    wishlist.search_catalog("farm", CATALOG)
    assert isinstance(wishlist._INDEX_CACHE, tuple)
    source, entries = wishlist._INDEX_CACHE
    assert source is CATALOG and entries
