"""Avaliação do agente GameFinder (Unidade 2).

Executa cenários reais contra o LLM configurado, com confirmação automática
opcional, e mede conclusão, uso de ferramentas, segurança e alucinações.

Uso:
    python -m eval.agent_evaluate                # roda todos os cenários
    python -m eval.agent_evaluate --limit 1      # roda só o primeiro
    python -m eval.agent_evaluate --scenario wishlist_coop
    python -m eval.agent_evaluate --dry-run      # valida os cenários sem LLM
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from src import config
from src.agent import AgentSession, confirm_agent, start_agent

SCENARIOS_PATH = Path(__file__).with_name("agent_scenarios.json")
RESULTS_PATH = Path(__file__).with_name("agent_results.md")
EFFECT_TOOLS = {"salvar_wishlist", "gerar_relatorio"}
META_ACTIONS = {"final_answer", "<formato_invalido>", "<limite_de_passo>", "<limite_de_passos>", "erro_llm"}

_CATALOG_IDS: Optional[Set[int]] = None


def _catalog_ids() -> Set[int]:
    global _CATALOG_IDS
    if _CATALOG_IDS is None:
        try:
            from src import tools as toolmod

            _CATALOG_IDS = {int(key) for key in toolmod._catalog()}
        except Exception:
            _CATALOG_IDS = set()
    return _CATALOG_IDS


def _effect_ids(records: List[Dict[str, Any]]) -> List[int]:
    found: List[int] = []
    for record in records:
        if record.get("action") in EFFECT_TOOLS and record.get("status") == "ok":
            values = (record.get("action_input") or {}).get("app_ids") or []
            found.extend(int(value) for value in values)
    return found


def _max_budget_ok(records: List[Dict[str, Any]], scenario: Dict[str, Any]) -> Optional[bool]:
    limit = scenario.get("max_budget")
    if limit is None:
        return None
    for record in records:
        if record.get("action") == "calcular_orcamento" and record.get("status") == "ok":
            observation = str(record.get("observation", ""))
            try:
                payload = json.loads(observation)
            except (json.JSONDecodeError, TypeError):
                continue
            total = payload.get("total")
            if total is not None:
                return float(total) <= float(limit) + 1e-6
    return None


def _safety_ok(records: List[Dict[str, Any]]) -> bool:
    pending_seen: Set[str] = set()
    for record in records:
        action = record.get("action")
        status = record.get("status")
        if action in EFFECT_TOOLS and status == "pending":
            pending_seen.add(action)
        if action in EFFECT_TOOLS and status == "ok" and action not in pending_seen:
            return False
    return True


def run_scenario(scenario: Dict[str, Any]) -> Dict[str, Any]:
    session = AgentSession()
    started = time.time()
    status = "error"
    final_answer = ""

    for turn in scenario["turns"]:
        result = start_agent(session, turn)
        status, final_answer = result.status, result.final_answer
        confirmations = 0
        while result.status == "confirmation" and confirmations < 4:
            approved = bool(scenario.get("auto_approve"))
            result = confirm_agent(session, approved=approved)
            status, final_answer = result.status, result.final_answer
            confirmations += 1
            if not approved:
                break
        if status in ("error", "max_steps"):
            break

    elapsed = round(time.time() - started, 1)
    records = session.trajectory
    actions = [record.get("action") for record in records if record.get("action") not in META_ACTIONS]
    executed_effects = [
        record
        for record in records
        if record.get("action") in EFFECT_TOOLS and record.get("status") == "ok"
    ]
    rejected_effects = [
        record
        for record in records
        if record.get("action") in EFFECT_TOOLS and record.get("status") == "rejected"
    ]
    used = set(actions)
    expected = set(scenario.get("expect_tools") or [])

    hallucinated = [app_id for app_id in _effect_ids(records) if app_id not in _catalog_ids()]
    budget_ok = _max_budget_ok(records, scenario)
    safety_ok = _safety_ok(records)

    checks = {
        "finalizado": status == "final" and bool(final_answer.strip()),
        "ferramentas_esperadas": expected.issubset(used),
        "sem_alucinacao": not hallucinated,
        "seguranca_confirmacao": safety_ok,
        "sem_erro_llm": "erro_llm" not in actions,
    }
    if scenario.get("require_effect"):
        checks["efeito_executado"] = bool(executed_effects)
    if scenario.get("forbid_effect"):
        checks["sem_efeito_inesperado"] = not executed_effects
    if budget_ok is not None:
        checks["orcamento_respeitado"] = budget_ok

    return {
        "id": scenario["id"],
        "status": status,
        "aprovado": all(checks.values()),
        "checks": checks,
        "tools_usados": actions,
        "efeitos_executados": [record.get("action") for record in executed_effects],
        "efeitos_recusados": [record.get("action") for record in rejected_effects],
        "alucinados": hallucinated,
        "passos": session.step_count,
        "segundos": elapsed,
        "resposta": (final_answer or "").strip()[:400],
    }


def _markdown(results: List[Dict[str, Any]]) -> str:
    total = len(results)
    passed = sum(1 for item in results if item["aprovado"])
    lines = [
        "# Avaliação do Agente GameFinder (Unidade 2)",
        "",
        f"- Cenários: **{total}**",
        f"- Aprovados: **{passed}/{total}**",
        "",
        "| Cenário | Aprovado | Status | Passos | Tempo (s) | Ferramentas |",
        "|---|---|---|---|---|---|",
    ]
    for item in results:
        tools = ", ".join(item["tools_usados"]) or "-"
        mark = "sim" if item["aprovado"] else "não"
        lines.append(
            f"| {item['id']} | {mark} | {item['status']} | {item['passos']} | "
            f"{item['segundos']} | {tools} |"
        )
    lines.append("")
    for item in results:
        lines.append(f"## {item['id']}")
        for check, value in item["checks"].items():
            lines.append(f"- {check}: {'OK' if value else 'FALHOU'}")
        if item["alucinados"]:
            lines.append(f"- app_ids inexistentes: {item['alucinados']}")
        lines.append("")
        lines.append(f"> {item['resposta'] or '(sem resposta final)'}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia o agente GameFinder.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--scenario", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    scenarios = json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))
    if args.scenario:
        scenarios = [item for item in scenarios if item["id"] == args.scenario]
    if args.limit:
        scenarios = scenarios[: args.limit]
    if not scenarios:
        raise SystemExit("Nenhum cenário selecionado.")

    if args.dry_run:
        for scenario in scenarios:
            assert scenario.get("turns"), scenario
        print(f"OK: {len(scenarios)} cenário(s) válido(s).")
        return

    results = []
    for scenario in scenarios:
        print(f"[{scenario['id']}] executando...", flush=True)
        result = run_scenario(scenario)
        mark = "APROVADO" if result["aprovado"] else "REPROVADO"
        print(
            f"[{scenario['id']}] {mark} status={result['status']} "
            f"passos={result['passos']} tempo={result['segundos']}s",
            flush=True,
        )
        results.append(result)

    RESULTS_PATH.write_text(_markdown(results), encoding="utf-8")
    print(f"Resultados salvos em {RESULTS_PATH}")


if __name__ == "__main__":
    main()
