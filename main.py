"""
Punto de entrada del agente ReAct con memoria persistente.

Uso:
    python main.py demo                      # corre los escenarios y guarda la traza en traces/
    python main.py chat --thread mi-sesion   # chat interactivo; reusar el thread_id = recordar
    python main.py history --thread X        # muestra el historial guardado en SQLite para un thread
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

import config
from graph import build_graph
from react_trace import TraceRecorder, Turno
from tools import reset_db_state


@asynccontextmanager
async def open_agent() -> AsyncIterator[tuple[CompiledStateGraph[Any, Any, Any, Any], AsyncSqliteSaver]]:
    """Abre la conexión SQLite (checkpointer) y compila el grafo con ella.

    AsyncSqliteSaver es la variante asíncrona de SqliteSaver (mismo formato de
    base, misma tabla de checkpoints); se usa porque todo el agente es async.
    """
    config.CHECKPOINT_DB.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(config.CHECKPOINT_DB)) as saver:
        await saver.setup()  # crea las tablas de checkpoints si no existen
        yield build_graph(checkpointer=saver), saver


def run_config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": config.RECURSION_LIMIT}


async def ask(
    graph: CompiledStateGraph[Any, Any, Any, Any],
    thread_id: str,
    pregunta: str,
    recorder: TraceRecorder,
) -> Turno:
    """Envía UN mensaje del usuario y deja que el grafo cicle hasta responder.

    Solo se manda el mensaje nuevo: el historial previo lo recupera el
    checkpointer a partir del thread_id.
    """
    turno = recorder.iniciar_turno(thread_id, pregunta)
    try:
        async for update in graph.astream(
            {"messages": [HumanMessage(pregunta)]},
            config=run_config(thread_id),
            stream_mode="updates",
        ):
            recorder.registrar_update(turno, update)
    except GraphRecursionError:
        recorder.anotar(
            turno,
            f"Se alcanzó recursion_limit={config.RECURSION_LIMIT}: el grafo se detuvo para evitar un bucle infinito.",
        )
    return turno


# --------------------------------------------------------------------------- #
# Modo demo: escenarios que cubren los criterios de aceptación
# --------------------------------------------------------------------------- #

DEMO_THREADS = ("demo-cliente-102", "demo-multipaso-carla", "demo-aclaracion-bruno")


async def demo() -> None:
    reset_db_state()
    recorder = TraceRecorder()

    async with open_agent() as (graph, saver):
        for tid in DEMO_THREADS:  # demo repetible: arranca cada thread vacío
            await saver.adelete_thread(tid)

        print("=" * 78)
        print("Escenario 1 · Ejemplo del enunciado (herramienta + respuesta)")
        print("=" * 78)
        await ask(graph, "demo-cliente-102", "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?", recorder)

        print("\n" + "=" * 78)
        print("Escenario 2 · Razonamiento multi-paso + reintento ante error transitorio")
        print("=" * 78)
        await ask(graph, "demo-multipaso-carla",
                  "¿Qué productos compró Carla Fernández en su pedido más caro y cuánto pagó?", recorder)

        print("\n" + "=" * 78)
        print("Escenario 3 · Información ambigua → el agente pide aclaración")
        print("=" * 78)
        await ask(graph, "demo-aclaracion-bruno", "¿Cuánto gastó Bruno en total en la tienda?", recorder)
        await ask(graph, "demo-aclaracion-bruno", "El de Rosario.", recorder)

    # Cerramos la conexión y abrimos una NUEVA (otro grafo, otro saver): si el
    # agente recuerda, es porque el estado se recuperó de SQLite, no de RAM.
    print("\n" + "=" * 78)
    print("Escenario 4 · Persistencia: conexión nueva a SQLite, mismo thread_id")
    print("=" * 78)
    async with open_agent() as (graph, _saver):
        turno = await ask(graph, "demo-cliente-102", "¿y el último?", recorder)
        recorder.anotar(turno, "Grafo y checkpointer recreados desde cero: el contexto ('cliente 102') "
                               "se recuperó de SQLite gracias al thread_id.")
        estado = await graph.aget_state(run_config("demo-cliente-102"))
        print(f"  [estado] mensajes guardados en el thread 'demo-cliente-102': {len(estado.values['messages'])}")

    json_path, log_path = recorder.guardar(
        config.TRACES_DIR,
        meta={
            "modelo": config.LLM_MODEL,
            "recursion_limit": config.RECURSION_LIMIT,
            "checkpointer": f"AsyncSqliteSaver ({config.CHECKPOINT_DB.name})",
        },
    )
    print(f"\nTraza guardada en:\n  {json_path}\n  {log_path}")


# --------------------------------------------------------------------------- #
# Modo chat interactivo
# --------------------------------------------------------------------------- #


async def chat(thread_id: str) -> None:
    recorder = TraceRecorder()
    async with open_agent() as (graph, _saver):
        previo = await graph.aget_state(run_config(thread_id))
        n = len(previo.values.get("messages", [])) if previo.values else 0
        print(f"thread_id='{thread_id}' · {n} mensajes previos recuperados de SQLite. "
              "Escribí 'salir' para terminar.")
        while True:
            pregunta = (await asyncio.to_thread(input, "\nVos: ")).strip()
            if pregunta.lower() in {"salir", "exit", "quit"}:
                break
            if pregunta:
                await ask(graph, thread_id, pregunta, recorder)
    recorder.guardar(config.TRACES_DIR, nombre=f"chat_{thread_id}")


async def history(thread_id: str) -> None:
    async with open_agent() as (graph, _saver):
        estado = await graph.aget_state(run_config(thread_id))
        mensajes = estado.values.get("messages", []) if estado.values else []
        if not mensajes:
            print(f"No hay historial para thread_id='{thread_id}'.")
            return
        for m in mensajes:
            if isinstance(m, HumanMessage):
                print(f"Usuario: {m.content}")
            elif isinstance(m, AIMessage) and m.tool_calls:
                print(f"Agente → {[f'{tc['name']}({tc['args']})' for tc in m.tool_calls]}")
            elif isinstance(m, AIMessage):
                print(f"Agente: {m.text}")
            elif isinstance(m, ToolMessage):
                print(f"  [{m.name}] {m.content}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # tildes y flechas en la consola de Windows

    parser = argparse.ArgumentParser(description="Agente ReAct con LangGraph + Claude + SQLite")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="Corre los escenarios de prueba y guarda la traza")
    for nombre in ("chat", "history"):
        p = sub.add_parser(nombre)
        p.add_argument("--thread", default="sesion-1", help="thread_id de la conversación")
    args = parser.parse_args()

    match args.cmd:
        case "demo":
            asyncio.run(demo())
        case "chat":
            asyncio.run(chat(args.thread))
        case "history":
            asyncio.run(history(args.thread))


if __name__ == "__main__":
    main()
