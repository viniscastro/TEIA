"""Configurações centralizadas do GameFinder RAG.

Carrega variáveis de ambiente do arquivo .env e expõe constantes tipadas
e caminhos de diretórios do projeto.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Diretório raiz do projeto
ROOT_DIR = Path(__file__).resolve().parent.parent

# Carrega o .env da raiz do projeto
load_dotenv(ROOT_DIR / ".env")

# Provedor e modelos
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "ollama").lower()
OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")

LLM_MODEL: str = os.getenv("LLM_MODEL", "qwen2.5:7b")
EMBED_MODEL_A: str = os.getenv("EMBED_MODEL_A", "nomic-embed-text")
EMBED_MODEL_B: str = os.getenv("EMBED_MODEL_B", "bge-m3")

# Tokens / APIs externas
HF_TOKEN: str = os.getenv("HF_TOKEN", "")
NVIDIA_API_KEY: str = os.getenv("NVIDIA_API_KEY", "")

# Configurações do servidor web (Gradio)
SERVER_NAME: str = os.getenv("SERVER_NAME", "0.0.0.0")
SERVER_PORT: int = int(os.getenv("SERVER_PORT", "7860"))

# Diretórios padrão
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
CHROMA_DIR: Path = Path(os.getenv("CHROMA_DIR") or DATA_DIR / "chroma")
PROMPTS_DIR: Path = ROOT_DIR / "src" / "prompts"
EVAL_DIR: Path = ROOT_DIR / "eval"

# Configuração do agente (Unidade 2)
AGENT_MODEL: str = os.getenv("AGENT_MODEL", LLM_MODEL)
AGENT_MAX_ITERATIONS: int = int(os.getenv("AGENT_MAX_ITERATIONS", "8"))
AGENT_MEMORY_WINDOW: int = int(os.getenv("AGENT_MEMORY_WINDOW", "6"))
AGENT_SUMMARY_TRIGGER_TOKENS: int = int(os.getenv("AGENT_SUMMARY_TRIGGER_TOKENS", "1200"))
AGENT_MAX_TOOL_RETRIES: int = int(os.getenv("AGENT_MAX_TOOL_RETRIES", "2"))
AGENT_TEMPERATURE: float = float(os.getenv("AGENT_TEMPERATURE", "0.2"))
AGENT_MAX_TOKENS: int = int(os.getenv("AGENT_MAX_TOKENS", "400"))

WISHLIST_DIR: Path = DATA_DIR / "wishlists"
REPORTS_DIR: Path = DATA_DIR / "reports"
AGENT_LOGS_DIR: Path = ROOT_DIR / "logs" / "agent"

# Garante que os diretórios existam
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)
WISHLIST_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
AGENT_LOGS_DIR.mkdir(parents=True, exist_ok=True)
