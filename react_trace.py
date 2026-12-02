"""
Registro de la traza ReAct (Razonamiento -> Acción -> Observación -> Respuesta).

Recorre las actualizaciones del grafo (astream, stream_mode="updates") y las
convierte en eventos legibles. Genera dos artefactos:
  - traces/traza_react.json : traza estructurada (para revisar/automatizar)
  - traces/traza_react.log  : la misma traza en texto, estilo del enunciado
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage

EventType = Literal["usuario", "razonamiento", "accion", "observacion", "respuesta", "error"]


@dataclass
class TraceEvent:
    paso: int
    tipo: EventType
    nodo: str
    contenido: Any
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


@dataclass
class Turno:
    thread_id: str
    pregunta: str
    eventos: list[TraceEvent] = field(default_factory=list)
    respuesta: str = ""
    llamadas_a_herramientas: int = 0
    nota: str = ""


def _texto(msg: AIMessage) -> str:
    """Extrae solo el texto visible de un AIMessage (ignora bloques de thinking/tool_use)."""
    if isinstance(msg.content, str):
        return msg.content.strip()
    partes = [b.get("text", "") for b in msg.content if isinstance(b, dict) and b.get("type") == "text"]
    return "\n".join(p for p in partes if p).strip()


def _parsear(contenido: Any) -> Any:
    if isinstance(contenido, str):
        try:
            return json.loads(contenido)
        except json.JSONDecodeError:
            return contenido
    return contenido


class TraceRecorder:
    """Acumula los turnos de una o varias conversaciones y los imprime/guarda."""

    def __init__(self, verbose: bool = True) -> None:
        self.turnos: list[Turno] = []
        self.verbose = verbose
        self._paso = 0

    def _emit(self, turno: Turno, tipo: EventType, nodo: str, contenido: Any, linea: str) -> None:
        self._paso += 1
        turno.eventos.append(TraceEvent(self._paso, tipo, nodo, contenido))
        if self.verbose:
            print(linea, flush=True)

    def iniciar_turno(self, thread_id: str, pregunta: str) -> Turno:
        self._paso = 0
        turno = Turno(thread_id=thread_id, pregunta=pregunta)
        self.turnos.append(turno)
        self._emit(turno, "usuario", "user", pregunta, f'\n[{thread_id}] Usuario: "{pregunta}"')
        return turno

    def registrar_update(self, turno: Turno, update: dict[str, Any]) -> None:
        """Procesa un chunk de astream(stream_mode='updates'): {nodo: {'messages': [...]}}."""
        for nodo, cambios in update.items():
            mensajes: list[AnyMessage] = (cambios or {}).get("messages", [])
            for msg in mensajes:
                if isinstance(msg, AIMessage):
                    texto = _texto(msg)
                    if msg.tool_calls:
                        if texto:
                            self._emit(turno, "razonamiento", nodo, texto, f"  → El agente razona: {texto}")
                        for tc in msg.tool_calls:
                            turno.llamadas_a_herramientas += 1
                            args = ", ".join(f"{k}={v!r}" for k, v in tc["args"].items())
                            self._emit(
                                turno, "accion", nodo,
                                {"herramienta": tc["name"], "args": tc["args"], "id": tc["id"]},
                                f"  → El agente decide usar la herramienta: {tc['name']}({args})",
                            )
                    else:
                        turno.respuesta = texto
                        self._emit(turno, "respuesta", nodo, texto,
                                   "  → El agente razona: no necesita más herramientas → responde.\n"
                                   f"  Respuesta: \"{texto}\"")
                elif isinstance(msg, ToolMessage):
                    es_error = msg.status == "error"
                    contenido = _parsear(msg.content)
                    etiqueta = "La herramienta devuelve ERROR" if es_error else "La herramienta devuelve"
                    self._emit(
                        turno, "error" if es_error else "observacion", nodo,
                        {"herramienta": msg.name, "resultado": contenido, "status": msg.status},
                        f"  → {etiqueta}: {json.dumps(contenido, ensure_ascii=False)}",
                    )

    def anotar(self, turno: Turno, nota: str) -> None:
        turno.nota = nota
        if self.verbose:
            print(f"  [nota] {nota}", flush=True)

    # ------------------------------------------------------------------ #
    def guardar(self, directorio: Path, nombre: str = "traza_react", meta: dict[str, Any] | None = None) -> tuple[Path, Path]:
        directorio.mkdir(parents=True, exist_ok=True)
        json_path = directorio / f"{nombre}.json"
        log_path = directorio / f"{nombre}.log"

        payload = {
            "generado": datetime.now().isoformat(timespec="seconds"),
            **(meta or {}),
            "turnos": [asdict(t) for t in self.turnos],
        }
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        lineas: list[str] = [f"# Traza ReAct · generada {payload['generado']}"]
        for k, v in (meta or {}).items():
            lineas.append(f"# {k}: {v}")
        for t in self.turnos:
            lineas.append("")
            lineas.append(f"[thread_id={t.thread_id}] Usuario: \"{t.pregunta}\"")
            for e in t.eventos[1:]:
                if e.tipo == "razonamiento":
                    lineas.append(f"  → El agente razona: {e.contenido}")
                elif e.tipo == "accion":
                    args = ", ".join(f"{k}={v!r}" for k, v in e.contenido["args"].items())
                    lineas.append(f"  → El agente decide usar la herramienta: {e.contenido['herramienta']}({args})")
                elif e.tipo in ("observacion", "error"):
                    etiqueta = "La herramienta devuelve ERROR" if e.tipo == "error" else "La herramienta devuelve"
                    lineas.append(f"  → {etiqueta}: {json.dumps(e.contenido['resultado'], ensure_ascii=False)}")
                elif e.tipo == "respuesta":
                    lineas.append("  → El agente razona: no necesita más herramientas → responde.")
                    lineas.append(f"  Respuesta: \"{e.contenido}\"")
            lineas.append(f"  (llamadas a herramientas en este turno: {t.llamadas_a_herramientas})")
            if t.nota:
                lineas.append(f"  [nota] {t.nota}")
        log_path.write_text("\n".join(lineas) + "\n", encoding="utf-8")
        return json_path, log_path
