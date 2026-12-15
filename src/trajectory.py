"""Registro da trajetória de execução do agente em arquivos JSONL."""

import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from src import config


class TrajectoryLogger:
    """Grava cada passo do agente em logs/agent/<sessão>.jsonl."""

    def __init__(self, session_id: str) -> None:
        config.AGENT_LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id
        self.path = config.AGENT_LOGS_DIR / f"{session_id}.jsonl"

    def log(
        self,
        step: int,
        thought: str,
        action: str,
        action_input: Any,
        observation: str,
        status: str = "ok",
        duration: Optional[float] = None,
    ) -> Dict[str, Any]:
        record = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "session_id": self.session_id,
            "step": step,
            "thought": thought,
            "action": action,
            "action_input": action_input,
            "observation": observation,
            "status": status,
            "duration": round(duration, 4) if duration is not None else None,
        }
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


def read_trajectory(path: str) -> List[Dict[str, Any]]:
    """Lê um arquivo de trajetória JSONL."""
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
