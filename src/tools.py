"""Ferramentas do agente com schema Pydantic e validação de argumentos.

Todas as ferramentas leem o catálogo local (games.parquet). `salvar_wishlist` e
`gerar_relatorio` têm efeito (gravam arquivos de exportação) e exigem confirmação
humana antes da execução. `adicionar_wishlist`, `remover_wishlist` e
`listar_wishlist` mexem na lista pessoal (`src/wishlist.py`) sem confirmação: o
usuário pediu a ação explicitamente e ela é reversível pela própria ferramenta.
"""

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Type

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from src import config
from src import wishlist as wishlist_store
from src.storage import steam_url, write_report, write_wishlist

_CATALOG: Optional[Dict[str, Dict[str, Any]]] = None


@dataclass
class ToolResult:
    ok: bool
    data: Any = None
    error: Optional[str] = None


@dataclass
class ToolSpec:
    name: str
    description: str
    args_model: Type[BaseModel]
    func: Callable[..., ToolResult]
    requires_confirmation: bool = False
    # Se True, `func(args, context)` recebe o contexto da sessão (ex.: jogos recentes).
    uses_context: bool = False


def _catalog() -> Dict[str, Dict[str, Any]]:
    global _CATALOG
    if _CATALOG is None:
        import pandas as pd

        df = pd.read_parquet(config.PROCESSED_DATA_DIR / "games.parquet")
        df["app_id"] = df["app_id"].astype(str)
        _CATALOG = {row["app_id"]: row.to_dict() for _, row in df.iterrows()}
    return _CATALOG


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _to_int(value: Any) -> int:
    try:
        number = float(value)
        if number != number:
            return 0
        return int(number)
    except (TypeError, ValueError):
        return 0


def _to_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    try:
        return bool(value) and value == value
    except Exception:
        return False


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


def _resolve_games(app_ids: List[Any]) -> Tuple[List[Dict[str, Any]], List[str]]:
    catalog = _catalog()
    games: List[Dict[str, Any]] = []
    missing: List[str] = []
    seen = set()
    for raw_id in app_ids:
        key = str(raw_id)
        if key in seen:
            continue
        seen.add(key)
        row = catalog.get(key)
        if row is None:
            missing.append(key)
            continue
        games.append(
            {
                "app_id": key,
                "name": str(row.get("name") or ""),
                "price": _to_float(row.get("price")),
                "tags": _tags(row.get("tags")),
                "genres": _tags(row.get("genres")),
                "short_description": str(row.get("short_description") or ""),
                "release_year": _to_int(row.get("release_year")),
            }
        )
    return games, missing


class BuscarJogosArgs(BaseModel):
    """Argumentos da busca semântica no catálogo."""

    query: str = Field(..., min_length=2, description="Pedido em linguagem natural para a busca vetorial.")
    preco_max: Optional[float] = Field(None, ge=0, description="Preço máximo em reais/dólares.")
    plataforma: Optional[Literal["windows", "mac", "linux"]] = Field(None, description="Plataforma desejada.")
    coop: Optional[bool] = Field(None, description="Restringir a jogos cooperativos.")
    multiplayer: Optional[bool] = Field(None, description="Restringir a jogos multiplayer.")
    ano_min: Optional[int] = Field(None, ge=1970, le=2100, description="Ano mínimo de lançamento.")
    k: int = Field(10, ge=1, le=30, description="Quantidade de candidatos a recuperar.")

    @field_validator("plataforma", mode="before")
    @classmethod
    def _normalize_platform(cls, value: Any) -> Any:
        if value is None or not isinstance(value, str):
            return value
        key = value.strip().lower()
        mapping = {
            "pc": "windows",
            "win": "windows",
            "windows": "windows",
            "windows 10": "windows",
            "windows 11": "windows",
            "mac": "mac",
            "macos": "mac",
            "mac os": "mac",
            "osx": "mac",
            "linux": "linux",
        }
        return mapping.get(key, value)


class DetalhesJogoArgs(BaseModel):
    """Argumentos para consultar os detalhes de um jogo."""

    app_id: int = Field(..., gt=0, description="app_id do jogo na Steam.")


class JogosParecidosArgs(BaseModel):
    """Argumentos para buscar jogos vetorialmente similares."""

    app_id: int = Field(..., gt=0, description="app_id do jogo de referência.")
    k: int = Field(5, ge=1, le=15, description="Quantidade de jogos similares.")


class CalcularOrcamentoArgs(BaseModel):
    """Argumentos para calcular o orçamento de uma lista de jogos."""

    app_ids: List[int] = Field(..., min_length=1, max_length=50, description="Lista de app_ids.")
    orcamento: float = Field(..., ge=0, description="Orçamento total disponível.")


class SalvarWishlistArgs(BaseModel):
    """Argumentos para gravar a wishlist em disco."""

    nome: str = Field(..., min_length=1, max_length=80, description="Nome da wishlist.")
    app_ids: List[int] = Field(..., min_length=1, max_length=50, description="Jogos que entrarão na wishlist.")
    observacao: Optional[str] = Field(None, max_length=500, description="Observação opcional.")


class GerarRelatorioArgs(BaseModel):
    """Argumentos para gerar um relatório em Markdown."""

    titulo: str = Field(..., min_length=1, max_length=100, description="Título do relatório.")
    app_ids: List[int] = Field(..., min_length=1, max_length=50, description="Jogos do relatório.")
    resumo: str = Field(..., min_length=1, max_length=2000, description="Resumo e justificativas.")


_JOGO_ALIASES = ("nome", "name", "game", "titulo", "title", "app_id", "id")


class _JogoArgs(BaseModel):
    """Base dos argumentos das ferramentas de wishlist.

    Modelos pequenos erram o nome do campo com frequência; aceitamos apelidos comuns
    ("nome", "app_id"...) e um número no lugar do texto.
    """

    jogo: str = Field(..., min_length=1, max_length=120, description="Nome do jogo (ou app_id).")

    @model_validator(mode="before")
    @classmethod
    def _accept_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if data.get("jogo") in (None, "", False):
            for alias in _JOGO_ALIASES:
                if data.get(alias) not in (None, "", False):
                    data["jogo"] = data[alias]
                    break
        if isinstance(data.get("jogo"), (int, float)) and not isinstance(data.get("jogo"), bool):
            data["jogo"] = str(int(data["jogo"]))
        return data


class AdicionarWishlistArgs(_JogoArgs):
    """Argumentos para adicionar um jogo à wishlist pessoal."""


class RemoverWishlistArgs(_JogoArgs):
    """Argumentos para remover um jogo da wishlist pessoal."""


class ListarWishlistArgs(BaseModel):
    """Listar a wishlist pessoal não precisa de argumentos."""


def _tool_buscar_jogos(args: BuscarJogosArgs) -> ToolResult:
    from src.indexer import COLLECTION_NOMIC
    from src.retriever import retrieve_candidates

    parsed = {
        "busca_semantica": args.query,
        "preco_max": args.preco_max,
        "plataforma": args.plataforma,
        "coop": args.coop,
        "multiplayer": args.multiplayer,
        "ano_min": args.ano_min,
    }
    result = retrieve_candidates(parsed, collection_name=COLLECTION_NOMIC, k=args.k)

    games = []
    for candidate in result.get("candidates", []):
        meta = candidate.get("metadata", {}) or {}
        distance = candidate.get("distance")
        games.append(
            {
                "app_id": str(candidate["app_id"]),
                "name": str(meta.get("name") or ""),
                "price": _to_float(meta.get("price")),
                "tags": _tags(meta.get("tags")),
                "distance": round(float(distance), 4) if distance is not None else None,
                "steam_url": steam_url(candidate["app_id"]),
            }
        )

    return ToolResult(
        ok=True,
        data={
            "jogos": games,
            "relaxed": bool(result.get("relaxed")),
            "message": result.get("message"),
        },
    )


def _tool_detalhes_jogo(args: DetalhesJogoArgs) -> ToolResult:
    row = _catalog().get(str(args.app_id))
    if row is None:
        return ToolResult(ok=False, error=f"app_id {args.app_id} não existe no catálogo.")
    detail = {
        "app_id": str(args.app_id),
        "name": str(row.get("name") or ""),
        "price": _to_float(row.get("price")),
        "tags": _tags(row.get("tags")),
        "genres": _tags(row.get("genres")),
        "short_description": str(row.get("short_description") or ""),
        "release_year": _to_int(row.get("release_year")),
        "total_reviews": _to_int(row.get("total_reviews")),
        "windows": _to_bool(row.get("windows")),
        "mac": _to_bool(row.get("mac")),
        "linux": _to_bool(row.get("linux")),
        "multiplayer": _to_bool(row.get("multiplayer")),
        "coop": _to_bool(row.get("coop")),
        "steam_url": steam_url(args.app_id),
    }
    return ToolResult(ok=True, data=detail)


def _tool_jogos_parecidos(args: JogosParecidosArgs) -> ToolResult:
    from src.similar import find_similar

    if str(args.app_id) not in _catalog():
        return ToolResult(ok=False, error=f"app_id {args.app_id} não existe no catálogo.")

    similar = find_similar(str(args.app_id), k=args.k)
    games = []
    for item in similar:
        meta = item.get("metadata", {}) or {}
        distance = item.get("distance")
        games.append(
            {
                "app_id": str(item["app_id"]),
                "name": str(meta.get("name") or ""),
                "price": _to_float(meta.get("price")),
                "tags": _tags(meta.get("tags")),
                "distance": round(float(distance), 4) if distance is not None else None,
                "steam_url": steam_url(item["app_id"]),
            }
        )
    return ToolResult(ok=True, data={"jogos": games})


def _tool_calcular_orcamento(args: CalcularOrcamentoArgs) -> ToolResult:
    games, missing = _resolve_games(args.app_ids)
    total = round(sum(game["price"] for game in games), 2)
    return ToolResult(
        ok=True,
        data={
            "itens": games,
            "total": total,
            "orcamento": round(float(args.orcamento), 2),
            "cabe": total <= args.orcamento,
            "sobra": round(float(args.orcamento) - total, 2),
            "nao_encontrados": missing,
        },
    )


def _tool_salvar_wishlist(args: SalvarWishlistArgs) -> ToolResult:
    games, missing = _resolve_games(args.app_ids)
    if not games:
        return ToolResult(ok=False, error="Nenhum app_id válido informado.")
    output = write_wishlist(args.nome, games, args.observacao or "")
    output["nao_encontrados"] = missing
    # Também alimenta a wishlist pessoal (aba "Minha Wishlist"), sem duplicar.
    novos = 0
    for game in games:
        if wishlist_store.add(game) == "added":
            novos += 1
    output["adicionados_minha_wishlist"] = novos
    return ToolResult(ok=True, data=output)


def _wishlist_brief(game: Dict[str, Any]) -> Dict[str, Any]:
    app_id = str(game.get("app_id", ""))
    return {
        "app_id": app_id,
        "name": str(game.get("name") or ""),
        "price": _to_float(game.get("price")),
        "steam_url": steam_url(app_id),
    }


def _tool_adicionar_wishlist(args: AdicionarWishlistArgs, context: Dict[str, Any]) -> ToolResult:
    resolution = wishlist_store.resolve_game(args.jogo, _catalog(), hints=context.get("recent_games"))
    if resolution.status == "ambiguous":
        return ToolResult(ok=True, data={"status": "ambiguo", "candidatos": resolution.candidates})
    if resolution.status == "not_found":
        return ToolResult(ok=True, data={"status": "nao_encontrado", "consulta": args.jogo})
    games, _missing = _resolve_games([resolution.game["app_id"]])
    if not games:
        return ToolResult(ok=True, data={"status": "nao_encontrado", "consulta": args.jogo})
    outcome = wishlist_store.add(games[0])
    return ToolResult(
        ok=True,
        data={
            "status": "adicionado" if outcome == "added" else "ja_estava",
            "jogo": _wishlist_brief(games[0]),
            "total_na_wishlist": len(wishlist_store.load()),
        },
    )


def _tool_remover_wishlist(args: RemoverWishlistArgs, context: Dict[str, Any]) -> ToolResult:
    resolution = wishlist_store.resolve_in_wishlist(args.jogo)
    if resolution.status == "ambiguous":
        return ToolResult(ok=True, data={"status": "ambiguo", "candidatos": resolution.candidates})
    if resolution.status == "not_found":
        return ToolResult(ok=True, data={"status": "nao_esta_na_lista", "consulta": args.jogo})
    game = resolution.game
    wishlist_store.remove(game["app_id"])
    return ToolResult(
        ok=True,
        data={
            "status": "removido",
            "jogo": _wishlist_brief(game),
            "total_na_wishlist": len(wishlist_store.load()),
        },
    )


def _tool_listar_wishlist(args: ListarWishlistArgs, context: Dict[str, Any]) -> ToolResult:
    items = wishlist_store.load()
    return ToolResult(
        ok=True,
        data={"quantidade": len(items), "jogos": [_wishlist_brief(item) for item in items]},
    )


def _tool_gerar_relatorio(args: GerarRelatorioArgs) -> ToolResult:
    games, missing = _resolve_games(args.app_ids)
    if not games:
        return ToolResult(ok=False, error="Nenhum app_id válido informado.")
    output = write_report(args.titulo, games, args.resumo)
    output["nao_encontrados"] = missing
    return ToolResult(ok=True, data=output)


TOOLS: Dict[str, ToolSpec] = {
    "buscar_jogos": ToolSpec(
        name="buscar_jogos",
        description=(
            "Busca semântica (RAG) no catálogo real de jogos da Steam. Use quando precisar "
            "descobrir jogos que atendam ao pedido. Retorna app_id, nome, preço e tags."
        ),
        args_model=BuscarJogosArgs,
        func=_tool_buscar_jogos,
        requires_confirmation=False,
    ),
    "detalhes_jogo": ToolSpec(
        name="detalhes_jogo",
        description="Consulta metadados de um jogo específico pelo app_id.",
        args_model=DetalhesJogoArgs,
        func=_tool_detalhes_jogo,
        requires_confirmation=False,
    ),
    "jogos_parecidos": ToolSpec(
        name="jogos_parecidos",
        description="Encontra jogos vetorialmente similares a um app_id de referência.",
        args_model=JogosParecidosArgs,
        func=_tool_jogos_parecidos,
        requires_confirmation=False,
    ),
    "calcular_orcamento": ToolSpec(
        name="calcular_orcamento",
        description="Calcula o total de uma lista de jogos e se cabe no orçamento informado.",
        args_model=CalcularOrcamentoArgs,
        func=_tool_calcular_orcamento,
        requires_confirmation=False,
    ),
    "salvar_wishlist": ToolSpec(
        name="salvar_wishlist",
        description=(
            "AÇÃO COM EFEITO: grava a wishlist em arquivos .json, .md e .html com deep links "
            "da Steam e adiciona os jogos à wishlist pessoal (aba Minha Wishlist). Exige confirmação humana."
        ),
        args_model=SalvarWishlistArgs,
        func=_tool_salvar_wishlist,
        requires_confirmation=True,
    ),
    "adicionar_wishlist": ToolSpec(
        name="adicionar_wishlist",
        description=(
            "Adiciona um jogo à wishlist PESSOAL do usuário (lista permanente, com link da Steam). "
            "Passe o NOME do jogo exatamente como o usuário disse; o sistema descobre o app_id. "
            "Não exige confirmação. Se o resultado for 'ambiguo', pergunte qual dos candidatos."
        ),
        args_model=AdicionarWishlistArgs,
        func=_tool_adicionar_wishlist,
        requires_confirmation=False,
        uses_context=True,
    ),
    "remover_wishlist": ToolSpec(
        name="remover_wishlist",
        description=(
            "Remove um jogo da wishlist PESSOAL do usuário. Passe o NOME do jogo como o usuário "
            "disse. Não exige confirmação. Se o resultado for 'ambiguo', pergunte qual dos candidatos."
        ),
        args_model=RemoverWishlistArgs,
        func=_tool_remover_wishlist,
        requires_confirmation=False,
        uses_context=True,
    ),
    "listar_wishlist": ToolSpec(
        name="listar_wishlist",
        description="Lista os jogos que estão na wishlist pessoal do usuário, com preço e link da Steam.",
        args_model=ListarWishlistArgs,
        func=_tool_listar_wishlist,
        requires_confirmation=False,
        uses_context=True,
    ),
    "gerar_relatorio": ToolSpec(
        name="gerar_relatorio",
        description=(
            "AÇÃO COM EFEITO: gera um relatório Markdown com os jogos e o resumo. "
            "Exige confirmação humana."
        ),
        args_model=GerarRelatorioArgs,
        func=_tool_gerar_relatorio,
        requires_confirmation=True,
    ),
}


# Ferramentas cujo resultado depende do estado da lista: repetir a mesma chamada
# (ex.: adicionar, remover e adicionar de novo) é legítimo e não é "duplicada".
STATEFUL_TOOLS = frozenset({"adicionar_wishlist", "remover_wishlist", "listar_wishlist"})


def describe_tools() -> str:
    lines = []
    for spec in TOOLS.values():
        schema = spec.args_model.model_json_schema()
        props = schema.get("properties", {})
        required = set(schema.get("required", []))
        params = []
        for name, info in props.items():
            if "anyOf" in info:
                types = [item.get("type") for item in info["anyOf"] if item.get("type") and item.get("type") != "null"]
                type_name = "|".join(types) or "any"
            else:
                type_name = info.get("type", "any")
            mark = "*" if name in required else ""
            params.append(f"{name}:{type_name}{mark}")
        confirmation = " [EFEITO: exige confirmacao]" if spec.requires_confirmation else ""
        lines.append(f"- {spec.name}({', '.join(params)}){confirmation}: {spec.description}")
    return "\n".join(lines)


def validate_args(spec: ToolSpec, raw_args: Any) -> Tuple[Optional[BaseModel], Optional[str]]:
    if raw_args is None:
        raw_args = {}
    if not isinstance(raw_args, dict):
        return None, "action_input deve ser um objeto JSON."
    # Modelos pequenos às vezes escrevem a chave como "jogo: " (copiando o formato da descrição).
    raw_args = {str(key).strip().rstrip(":").strip(): value for key, value in raw_args.items()}
    try:
        return spec.args_model.model_validate(raw_args), None
    except ValidationError as exc:
        fields = ", ".join(spec.args_model.model_fields) or "(nenhum)"
        return None, f"{exc}\nCampos esperados em action_input: {fields}. Use exatamente esses nomes."


def execute(spec: ToolSpec, args: BaseModel, context: Optional[Dict[str, Any]] = None) -> ToolResult:
    try:
        if spec.uses_context:
            return spec.func(args, context or {})
        return spec.func(args)
    except Exception as exc:
        return ToolResult(ok=False, error=f"{type(exc).__name__}: {exc}")
