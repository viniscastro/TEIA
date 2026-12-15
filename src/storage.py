"""Persistência segura de artefatos do agente (wishlist e relatórios).

Grava arquivos apenas dentro de diretórios sandbox (data/wishlists e data/reports),
gerando também deep links para a loja da Steam.
"""

import html
import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from src import config


def steam_url(app_id: Any) -> str:
    """Monta a URL pública do jogo na loja da Steam."""
    return f"https://store.steampowered.com/app/{app_id}"


def _slug(text: str) -> str:
    """Converte um texto livre em nome de arquivo seguro."""
    normalized = unicodedata.normalize("NFKD", str(text))
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^A-Za-z0-9]+", "_", ascii_text).strip("_").lower()
    return slug[:60] or "wishlist"


def _safe_path(base: Path, filename: str) -> Path:
    """Garante que o caminho final permaneça dentro do diretório sandbox."""
    base_resolved = base.resolve()
    target = (base_resolved / filename).resolve()
    if target != base_resolved and base_resolved not in target.parents:
        raise ValueError("Caminho de destino inválido")
    return target


def _price(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _tags(value: Any) -> str:
    if value is None:
        return ""
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        try:
            value = value.tolist()
        except Exception:
            pass
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value)
    return str(value)


def _ensure_game(game: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "app_id": str(game.get("app_id", "")),
        "name": str(game.get("name") or "Jogo sem nome"),
        "price": _price(game.get("price")),
        "tags": _tags(game.get("tags")),
        "motivo": str(game.get("motivo") or ""),
        "steam_url": steam_url(game.get("app_id", "")),
    }


def _markdown_list(games: List[Dict[str, Any]]) -> str:
    lines = []
    for index, game in enumerate(games, start=1):
        line = (
            f"{index}. [{game['name']}]({game['steam_url']}) - "
            f"${game['price']:.2f} | {game['tags'][:120]}"
        )
        if game["motivo"]:
            line += f"\n   - Motivo: {game['motivo']}"
        lines.append(line)
    return "\n".join(lines)


def _html_page(title: str, games: List[Dict[str, Any]], observacao: str = "") -> str:
    items = []
    for game in games:
        items.append(
            "<li style='margin:10px 0'>"
            f"<a href='{game['steam_url']}' target='_blank' "
            f"style='color:#66c0f4;font-weight:bold'>{html.escape(game['name'])}</a>"
            f" &mdash; ${game['price']:.2f}"
            f"<br><small style='color:#b8b8b8'>{html.escape(game['tags'][:160])}</small></li>"
        )
    note = f"<p style='color:#b8b8b8'>{html.escape(observacao)}</p>" if observacao else ""
    return (
        "<!doctype html><html lang='pt-br'><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title></head>"
        "<body style='background:#1b2838;color:#e6e6e6;font-family:Segoe UI,Arial,sans-serif;padding:24px'>"
        f"<h1>{html.escape(title)}</h1>{note}"
        "<p style='color:#8f98a0'>Clique em cada jogo para abrir a página na Steam e adicioná-lo à sua wishlist.</p>"
        "<ul style='list-style:none;padding:0'>" + "".join(items) + "</ul></body></html>"
    )


def write_wishlist(nome: str, games: List[Dict[str, Any]], observacao: str = "") -> Dict[str, Any]:
    """Grava a wishlist em JSON, Markdown e HTML (com deep links da Steam)."""
    prepared = [_ensure_game(game) for game in games]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{_slug(nome)}_{stamp}"
    config.WISHLIST_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        "nome": nome,
        "criado_em": datetime.now().isoformat(timespec="seconds"),
        "observacao": observacao,
        "quantidade": len(prepared),
        "jogos": prepared,
    }

    json_path = _safe_path(config.WISHLIST_DIR, base_name + ".json")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [f"# Wishlist: {nome}", ""]
    if observacao:
        md_lines += [observacao, ""]
    md_lines += [
        f"Gerada em {payload['criado_em']} | {len(prepared)} jogos",
        "",
        _markdown_list(prepared),
    ]
    md_path = _safe_path(config.WISHLIST_DIR, base_name + ".md")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    html_path = _safe_path(config.WISHLIST_DIR, base_name + ".html")
    html_path.write_text(_html_page(f"Wishlist: {nome}", prepared, observacao), encoding="utf-8")

    return {
        "nome": nome,
        "quantidade": len(prepared),
        "json": str(json_path),
        "markdown": str(md_path),
        "html": str(html_path),
        "steam_urls": [game["steam_url"] for game in prepared],
    }


def write_report(titulo: str, games: List[Dict[str, Any]], resumo: str) -> Dict[str, Any]:
    """Grava um relatório Markdown com os jogos e o resumo do agente."""
    prepared = [_ensure_game(game) for game in games]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{_slug(titulo)}_{stamp}"
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    lines = [
        f"# {titulo}",
        "",
        resumo,
        "",
        f"Gerado em {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Jogos",
        "",
        _markdown_list(prepared),
    ]
    md_path = _safe_path(config.REPORTS_DIR, base_name + ".md")
    md_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "titulo": titulo,
        "quantidade": len(prepared),
        "markdown": str(md_path),
    }
