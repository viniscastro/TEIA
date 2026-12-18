"""Wishlist pessoal e persistente do GameFinder.

Uma única lista, gravada em `data/wishlists/minha_wishlist.json`, alimentada pelo
agente, pelo seletor da aba "Recomendar" e pela aba "Minha Wishlist". Este módulo é
a única fonte de verdade: armazenamento atômico, resolução de nome para jogo e HTML.
"""

import html
import json
import logging
import os
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from src import config
from src.storage import _safe_path, steam_url

logger = logging.getLogger(__name__)

WISHLIST_FILE_NAME = "minha_wishlist.json"
_VERSION = 1
_LOCK = threading.RLock()


def wishlist_path() -> Path:
    """Caminho do arquivo da lista, validado dentro do diretório de wishlists."""
    config.WISHLIST_DIR.mkdir(parents=True, exist_ok=True)
    return _safe_path(config.WISHLIST_DIR, WISHLIST_FILE_NAME)


def _quarantine(path: Path) -> None:
    """Renomeia um arquivo ilegível, sem apagar o conteúdo original."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = path.with_name(f"{path.name}.corrompido-{stamp}")
    counter = 1
    while target.exists():
        target = path.with_name(f"{path.name}.corrompido-{stamp}_{counter}")
        counter += 1
    path.rename(target)
    logger.warning("Wishlist ilegível movida para %s; começando uma lista vazia.", target)


def _read() -> List[Dict[str, Any]]:
    path = wishlist_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        games = data["jogos"]
        if not isinstance(games, list) or not all(isinstance(g, dict) for g in games):
            raise ValueError("formato inesperado")
        return games
    except (OSError, ValueError, KeyError, TypeError):
        _quarantine(path)
        return []


def _write(items: List[Dict[str, Any]]) -> None:
    path = wishlist_path()
    tmp = path.with_name(path.name + ".tmp")
    payload = {"versao": _VERSION, "jogos": items}
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load() -> List[Dict[str, Any]]:
    """Jogos da lista, do mais antigo para o mais novo."""
    with _LOCK:
        return _read()


def contains(app_id: Any) -> bool:
    return any(item.get("app_id") == str(app_id) for item in load())


def add(game: Dict[str, Any]) -> str:
    """Adiciona um jogo. Devolve "added" ou "already" (sem duplicar)."""
    app_id = str(game.get("app_id", "")).strip()
    if not app_id:
        raise ValueError("Jogo sem app_id")
    with _LOCK:
        items = _read()
        if any(item.get("app_id") == app_id for item in items):
            return "already"
        try:
            price = float(game.get("price") or 0.0)
        except (TypeError, ValueError):
            price = 0.0
        items.append(
            {
                "app_id": app_id,
                "name": str(game.get("name") or "Jogo sem nome"),
                "price": price,
                "tags": str(game.get("tags") or ""),
                "steam_url": steam_url(app_id),
                "added_at": datetime.now().isoformat(timespec="seconds"),
            }
        )
        _write(items)
        return "added"


def remove(app_id: Any) -> bool:
    """Remove um jogo pelo app_id. Devolve False se ele não estava na lista."""
    key = str(app_id)
    with _LOCK:
        items = _read()
        kept = [item for item in items if item.get("app_id") != key]
        if len(kept) == len(items):
            return False
        _write(kept)
        return True


# ---------------------------------------------------------------- resolução

# Pontos de partida validados pelos testes (ajustáveis).
_FOUND_MIN = 0.8  # nota mínima para aceitar um único candidato sem perguntar
_CLOSE_MIN = 0.6  # nota mínima para um jogo entrar na lista de candidatos
_CLOSE_GAP = 0.1  # candidatos a até 0,1 da melhor nota contam como "empate"
_MAX_CANDIDATES = 5


@dataclass
class Resolution:
    """Resultado de procurar um jogo pelo nome."""

    status: Literal["found", "ambiguous", "not_found"]
    game: Optional[Dict[str, Any]] = None
    candidates: List[Dict[str, Any]] = field(default_factory=list)


def normalize(text: Any) -> str:
    """Minúsculas, sem acento e sem pontuação, com espaços únicos."""
    decomposed = unicodedata.normalize("NFKD", str(text or ""))
    ascii_text = decomposed.encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", " ", ascii_text).strip()


_Entry = Tuple[str, str, List[str], Dict[str, Any]]  # (nome normalizado, app_id, tokens, jogo)
# (catálogo de origem, entradas). Uma única atribuição troca as duas peças juntas,
# então threads concorrentes nunca veem a fonte de um catálogo com as entradas de outro.
_INDEX_CACHE: Tuple[Any, List[_Entry]] = (None, [])


def _entries(games: Dict[str, Dict[str, Any]]) -> List[_Entry]:
    """Índice de nomes normalizados; refeito só quando o catálogo muda de objeto."""
    global _INDEX_CACHE
    source, entries = _INDEX_CACHE
    if source is not games:
        entries = []
        for app_id, game in games.items():
            norm = normalize(game.get("name"))
            if norm:
                entries.append((norm, str(app_id), norm.split(), game))
        _INDEX_CACHE = (games, entries)
    return entries


def _score(query: str, query_tokens: List[str], entry: _Entry) -> float:
    norm, _app_id, tokens, _game = entry
    if query == norm:
        return 1.0
    if all(any(token.startswith(q) for token in tokens) for q in query_tokens):
        return 0.8 + 0.1 * min(1.0, len(query) / len(norm))
    matcher = SequenceMatcher(None, query, norm)
    if matcher.real_quick_ratio() < _CLOSE_MIN or matcher.quick_ratio() < _CLOSE_MIN:
        return 0.0
    return matcher.ratio()


def _brief(game: Dict[str, Any]) -> Dict[str, Any]:
    return {"app_id": str(game.get("app_id", "")), "name": str(game.get("name") or "")}


def _ranked(query: str, games: Dict[str, Dict[str, Any]]) -> List[Tuple[float, Dict[str, Any]]]:
    query_tokens = query.split()
    scored = []
    for entry in _entries(games):
        score = _score(query, query_tokens, entry)
        if score >= _CLOSE_MIN:
            scored.append((score, entry[3]))
    scored.sort(key=lambda item: (-item[0], item[1].get("name", ""), str(item[1].get("app_id", ""))))
    return scored


def resolve_game(
    query: str,
    catalog: Dict[str, Dict[str, Any]],
    hints: Optional[List[Dict[str, Any]]] = None,
) -> Resolution:
    """Descobre qual jogo o usuário quis dizer.

    `catalog` é `{app_id: linha}`; `hints` são jogos que o agente mostrou na sessão
    (usados só para desempatar). Nunca escolhe entre jogos igualmente prováveis:
    nesse caso devolve "ambiguous" com até 5 candidatos.
    """
    raw = str(query or "").strip()
    if not raw:
        return Resolution("not_found")
    if raw.isdigit() and raw in catalog:
        return Resolution("found", catalog[raw])

    norm = normalize(raw)
    if not norm:
        return Resolution("not_found")
    hint_ids = {str(h.get("app_id")) for h in (hints or [])}

    ranked = _ranked(norm, catalog)
    if not ranked:
        return Resolution("not_found")

    exact = [game for score, game in ranked if score == 1.0]
    if len(exact) == 1:
        return Resolution("found", exact[0])

    top = ranked[0][0]
    close = [game for score, game in ranked if score >= max(_CLOSE_MIN, top - _CLOSE_GAP)]
    if len(close) == 1:
        if top >= _FOUND_MIN:
            return Resolution("found", close[0])
        return Resolution("ambiguous", None, [_brief(close[0])])

    hinted = [game for game in close if str(game.get("app_id")) in hint_ids]
    if len(hinted) == 1:
        return Resolution("found", hinted[0])
    ordered = hinted + [game for game in close if game not in hinted]
    return Resolution("ambiguous", None, [_brief(g) for g in ordered[:_MAX_CANDIDATES]])


def resolve_in_wishlist(query: str) -> Resolution:
    """Mesma lógica de `resolve_game`, mas só entre os jogos que já estão na lista."""
    items = {item["app_id"]: item for item in load() if item.get("app_id")}
    return resolve_game(query, items)


def search_catalog(query: str, catalog: Dict[str, Dict[str, Any]], limit: int = 10) -> List[Dict[str, Any]]:
    """Jogos do catálogo que combinam com o texto, do melhor para o pior (para a busca manual)."""
    norm = normalize(query)
    if not norm:
        return []
    return [game for _score_value, game in _ranked(norm, catalog)[:limit]]


# ---------------------------------------------------------------- apresentação

def _price(game: Dict[str, Any]) -> float:
    try:
        return float(game.get("price") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def choices_for(items: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """Pares (rótulo, app_id) para dropdowns do Gradio."""
    return [(f"{item.get('name', '')} (${_price(item):.2f})", str(item.get("app_id", ""))) for item in items]


def render_html(items: List[Dict[str, Any]]) -> str:
    """Cartões da wishlist com link para a página do jogo na Steam."""
    if not items:
        return (
            "<p style='padding:16px;border:1px dashed #555;border-radius:8px;color:#b8b8b8'>"
            "Sua wishlist está vazia. Adicione jogos pela aba Recomendar, pela conversa com o agente "
            "(\"coloque tal jogo na minha wishlist\") ou pela busca abaixo.</p>"
        )
    count = len(items)
    label = f"{count} jogo" + ("" if count == 1 else "s")
    cards = []
    for item in items:
        name = html.escape(str(item.get("name") or "Jogo sem nome"))
        link = html.escape(str(item.get("steam_url") or steam_url(item.get("app_id", ""))), quote=True)
        tags = html.escape(str(item.get("tags") or "")[:100])
        added = html.escape(str(item.get("added_at") or "")[:10])
        cards.append(
            "<div style='border:1px solid #333;border-radius:8px;padding:14px;background:#1e1e1e'>"
            f"<h3 style='margin:0 0 6px 0'>{name}</h3>"
            f"<p style='margin:4px 0'><strong>Preço:</strong> ${_price(item):.2f}</p>"
            f"<p style='margin:4px 0;color:#b8b8b8'>{tags}</p>"
            f"<p style='margin:4px 0;color:#8f98a0'>Adicionado em {added}</p>"
            f"<a href='{link}' target='_blank' style='color:#66c0f4'>Ver na Steam →</a>"
            "</div>"
        )
    return (
        f"<h3 style='margin:0 0 12px 0'>Minha wishlist — {label}</h3>"
        "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px'>"
        + "".join(cards)
        + "</div>"
    )
