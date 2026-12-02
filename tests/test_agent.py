"""
Tests offline (sin API key): herramientas, grafo, persistencia y recursion_limit.

Para probar el grafo sin gastar tokens usamos un chat model falso que devuelve
AIMessages predefinidos (con o sin tool_calls).
"""
from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import ToolException
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graph import build_graph  # noqa: E402
from tools import buscar_cliente, buscar_pedidos, detalle_pedido, reset_db_state  # noqa: E402


class FakeToolModel(GenericFakeChatModel):
    """Chat model falso que acepta bind_tools (lo ignora y devuelve mensajes en orden)."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeToolModel":
        return self


def tool_call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def cfg(thread_id: str, limit: int = 12) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": limit}


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    reset_db_state()
    yield


# --------------------------------------------------------------------------- #
# Herramientas
# --------------------------------------------------------------------------- #


async def test_buscar_pedidos_cliente_102() -> None:
    r = await buscar_pedidos.ainvoke({"cliente_id": 102})
    assert r["pedidos"] == 3
    assert r["total"] == 14500
    assert r["lista"][-1]["pedido_id"] == "P-5003"


async def test_buscar_cliente_ignora_tildes_y_devuelve_ambiguos() -> None:
    r = await buscar_cliente.ainvoke({"nombre": "bruno"})
    assert {c["cliente_id"] for c in r["coincidencias"]} == {102, 104}
    r = await buscar_cliente.ainvoke({"nombre": "fernandez"})
    assert r["coincidencias"][0]["cliente_id"] == 103


async def test_errores_de_herramientas() -> None:
    with pytest.raises(ToolException):
        await buscar_pedidos.ainvoke({"cliente_id": 999})
    with pytest.raises(ToolException):
        await detalle_pedido.ainvoke({"pedido_id": "9999"})
    # Falla transitoria: primera llamada falla, la segunda funciona
    with pytest.raises(ToolException, match="transitorio"):
        await buscar_pedidos.ainvoke({"cliente_id": 103})
    assert (await buscar_pedidos.ainvoke({"cliente_id": 103}))["pedidos"] == 2


# --------------------------------------------------------------------------- #
# Grafo + persistencia
# --------------------------------------------------------------------------- #


async def test_ciclo_react_multipaso_y_error_vuelve_al_llm() -> None:
    llm = FakeToolModel(messages=iter([
        tool_call("buscar_cliente", {"nombre": "Carla"}, "c1"),
        tool_call("buscar_pedidos", {"cliente_id": 103}, "c2"),   # falla (transitorio)
        tool_call("buscar_pedidos", {"cliente_id": 103}, "c3"),   # reintento
        AIMessage(content="Carla tuvo 2 pedidos."),
    ]))
    async with AsyncSqliteSaver.from_conn_string(":memory:") as saver:
        graph = build_graph(checkpointer=saver, llm=llm)
        out = await graph.ainvoke({"messages": [HumanMessage("pedidos de Carla")]}, cfg("t-multi"))

    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 3  # la herramienta se invocó >= 2 veces
    assert tool_msgs[1].status == "error"  # el error no rompió el grafo: volvió como mensaje
    assert tool_msgs[2].status == "success"
    assert out["messages"][-1].content == "Carla tuvo 2 pedidos."


async def test_memoria_por_thread_id_en_sqlite(tmp_path: Path) -> None:
    db = str(tmp_path / "ckpt.sqlite")
    llm1 = FakeToolModel(messages=iter([
        tool_call("buscar_pedidos", {"cliente_id": 102}, "c1"),
        AIMessage(content="3 pedidos, total $14.500."),
    ]))
    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        graph = build_graph(checkpointer=saver, llm=llm1)
        await graph.ainvoke({"messages": [HumanMessage("pedidos del cliente 102")]}, cfg("t-mem"))

    # Conexión NUEVA al mismo archivo: el historial tiene que seguir ahí.
    llm2 = FakeToolModel(messages=iter([AIMessage(content="El último es P-5003.")]))
    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        graph = build_graph(checkpointer=saver, llm=llm2)
        out = await graph.ainvoke({"messages": [HumanMessage("¿y el último?")]}, cfg("t-mem"))
        otro = await graph.aget_state(cfg("otro-thread"))

    contenidos = [m.content for m in out["messages"]]
    assert "pedidos del cliente 102" in contenidos      # recuerda el turno anterior
    assert len(out["messages"]) == 6
    assert not otro.values                                # otro thread_id = memoria aislada


async def test_recursion_limit_corta_bucles_infinitos() -> None:
    bucle = FakeToolModel(messages=iter(
        tool_call("buscar_pedidos", {"cliente_id": 101}, f"c{i}") for i in range(100)
    ))
    async with AsyncSqliteSaver.from_conn_string(":memory:") as saver:
        graph = build_graph(checkpointer=saver, llm=bucle)
        with pytest.raises(GraphRecursionError):
            await graph.ainvoke({"messages": [HumanMessage("loop")]}, cfg("t-loop", limit=10))


def test_estructura_del_grafo() -> None:
    graph = build_graph(checkpointer=None, llm=FakeToolModel(messages=iter([])))
    g = graph.get_graph()
    assert {"agent", "tools"} <= set(g.nodes)
    aristas = {(e.source, e.target) for e in g.edges}
    assert ("__start__", "agent") in aristas
    assert ("agent", "tools") in aristas and ("agent", "__end__") in aristas  # condicional
    assert ("tools", "agent") in aristas  # ciclo
