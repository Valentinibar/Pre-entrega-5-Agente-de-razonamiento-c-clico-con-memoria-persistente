"""
Fase 2 · Estado y grafo  +  Fase 3 · Persistencia.

    START ──► agent ──(tools_condition)──► tools ──┐
                ▲   └────────► END                  │
                └───────────────────────────────────┘   (ciclo ReAct)

- El estado hereda de MessagesState (lista de mensajes con el reducer
  add_messages: cada nodo AGREGA mensajes, no pisa el historial).
- El nodo "agent" llama a Claude con las herramientas vinculadas (bind_tools).
- tools_condition decide sola si el último AIMessage pidió herramientas
  (-> "tools") o si ya es la respuesta final (-> END). No hay if/else manual
  sobre el contenido del prompt: el LLM decide.
- El nodo "tools" (ToolNode) ejecuta las llamadas y devuelve ToolMessages
  al agente; si una herramienta falla, el error vuelve como mensaje.
- El grafo se compila con un checkpointer SQLite: cada paso se guarda bajo
  el thread_id de la configuración.
"""
from __future__ import annotations

from datetime import date
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, SystemMessage, trim_messages
from langchain_core.runnables import Runnable
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

import config
from tools import TOOLS

SYSTEM_PROMPT = f"""Sos el asistente de atención al cliente de la tienda online TechStore.
Fecha de hoy: {date.today().isoformat()}.

Respondé SIEMPRE con datos obtenidos de las herramientas; nunca inventes clientes, pedidos ni montos.
Cómo trabajar:
- Si te falta un dato para llamar a una herramienta (ej. el cliente_id), conseguilo con otra herramienta.
- Podés encadenar varias herramientas hasta tener todo lo necesario para responder.
- Si una herramienta devuelve un error, leelo: si es transitorio reintentá; si faltan datos o hay
  varias coincidencias posibles, pedile una aclaración al usuario en lugar de adivinar.
- Usá el contexto de la conversación para resolver referencias como "¿y el último?".
Respondé en español rioplatense, breve y claro. Formateá los montos como $14.500."""


class AgentState(MessagesState):
    """Estado del agente. Hereda `messages: Annotated[list[AnyMessage], add_messages]`.

    No agregamos campos extra a propósito: el estado solo guarda lo que debe
    persistir entre pasos (el historial). Los objetos de infraestructura (LLM,
    conexión a SQLite) viven fuera del estado.
    """


def build_llm() -> BaseChatModel:
    """Claude vía langchain-anthropic. (Haiku 5.5 no admite `temperature` custom.)"""
    return ChatAnthropic(
        model=config.LLM_MODEL,
        max_tokens=config.LLM_MAX_TOKENS,
        api_key=config.anthropic_api_key(),
        max_retries=2,
    )


def _recortar_historial(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Evita el 'estado sucio': manda al LLM solo los últimos N mensajes.

    start_on="human" garantiza que el recorte empiece en un turno del usuario,
    así nunca queda un ToolMessage huérfano sin su tool_call.
    """
    return trim_messages(
        messages,
        max_tokens=config.MAX_HISTORY_MESSAGES,
        token_counter=len,  # cuenta mensajes, no tokens
        strategy="last",
        start_on="human",
        include_system=False,
    )


def build_graph(
    checkpointer: BaseCheckpointSaver[Any] | None,
    llm: BaseChatModel | None = None,
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    """Construye y compila el StateGraph del agente ReAct."""
    model: Runnable[Any, Any] = (llm or build_llm()).bind_tools(TOOLS)

    async def agent(state: AgentState) -> dict[str, list[AnyMessage]]:
        """Nodo del modelo: razona y decide si llamar herramientas o responder."""
        historial = _recortar_historial(state["messages"])
        respuesta = await model.ainvoke([SystemMessage(SYSTEM_PROMPT), *historial])
        return {"messages": [respuesta]}

    def formatear_error(error: Exception) -> str:
        """Convierte la excepción de una herramienta en un mensaje para el LLM."""
        return f"ERROR de la herramienta: {error}"

    tools_node = ToolNode(TOOLS, handle_tool_errors=formatear_error)

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent)
    workflow.add_node("tools", tools_node)
    workflow.add_edge(START, "agent")
    # Arista condicional: el propio AIMessage decide el camino.
    workflow.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    # Retorno al modelo con la observación -> esto cierra el CICLO ReAct.
    workflow.add_edge("tools", "agent")

    return workflow.compile(checkpointer=checkpointer)
