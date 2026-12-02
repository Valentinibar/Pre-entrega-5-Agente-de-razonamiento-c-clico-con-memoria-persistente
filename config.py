"""
Configuración centralizada del proyecto.

Todas las credenciales y parámetros se leen desde variables de entorno (.env);
nunca se escriben en el código.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Final

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR: Final[Path] = Path(__file__).resolve().parent
DATA_DIR: Final[Path] = ROOT_DIR / "data"
TRACES_DIR: Final[Path] = ROOT_DIR / "traces"


def _require(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value or value.startswith("tu-"):
        raise RuntimeError(
            f"Falta la variable de entorno {name}. "
            "Copiá .env.example a .env y completá tu clave."
        )
    return value


def anthropic_api_key() -> str:
    return _require("ANTHROPIC_API_KEY")


# --- LLM (Claude / Anthropic) ---------------------------------------------------
LLM_MODEL: Final[str] = os.getenv("LLM_MODEL", "claude-haiku-5-5")
LLM_MAX_TOKENS: Final[int] = int(os.getenv("LLM_MAX_TOKENS", "4096"))

# --- Persistencia (checkpointer SQLite) -----------------------------------------
CHECKPOINT_DB: Final[Path] = Path(
    os.getenv("CHECKPOINT_DB", str(DATA_DIR / "checkpoints.sqlite"))
)

# --- Control del ciclo ReAct --------------------------------------------------
# Techo de "super-pasos" del grafo por invocación. Cada vuelta agente->tools
# consume 2 pasos: con 12 entran hasta 5 rondas de herramientas (+ la respuesta)
# antes de cortar (evita bucles infinitos y costos inesperados en la API).
RECURSION_LIMIT: Final[int] = int(os.getenv("RECURSION_LIMIT", "12"))

# --- Gestión del contexto ("estado sucio") --------------------------------------
# El checkpoint guarda el historial COMPLETO, pero al LLM solo le mandamos los
# últimos N mensajes (recortando siempre en el inicio de un turno humano, para
# no separar un tool_call de su resultado).
MAX_HISTORY_MESSAGES: Final[int] = int(os.getenv("MAX_HISTORY_MESSAGES", "40"))
