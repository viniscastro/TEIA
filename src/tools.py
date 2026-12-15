"""Ferramentas do agente com schema Pydantic e validação de argumentos.

Todas as ferramentas leem o catálogo local (games.parquet). Apenas
`salvar_wishlist` e `gerar_relatorio` têm efeito (gravam arquivos) e exigem
confirmação humana antes da execução.
"""

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Type

from pydantic import BaseModel, Field, ValidationError, field_validator

from src import config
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
    func: Callable[[BaseModel], ToolResult]
    requires_confirmation: bool = False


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
    return ToolResult(ok=True, data=output)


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
            "da Steam. Exige confirmação humana."
        ),
        args_model=SalvarWishlistArgs,
        func=_tool_salvar_wishlist,
        requires_confirmation=True,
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
    try:
        return spec.args_model.model_validate(raw_args), None
    except ValidationError as exc:
        return None, str(exc)


def execute(spec: ToolSpec, args: BaseModel) -> ToolResult:
    try:
        return spec.func(args)
    except Exception as exc:
        return ToolResult(ok=False, error=f"{type(exc).__name__}: {exc}")
