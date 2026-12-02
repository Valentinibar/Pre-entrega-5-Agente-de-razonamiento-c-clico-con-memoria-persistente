"""
Fase 1 · El contrato de herramientas.

Simulamos la base de datos de una tienda online ("TechStore"). Cada herramienta
es una corrutina decorada con @tool cuyo docstring es el contrato que lee el LLM:
qué hace, cuándo usarla, qué parámetros recibe y qué devuelve.

Manejo de errores: las herramientas NO rompen el grafo. Cuando algo falla
lanzan ToolException; el ToolNode (handle_tool_errors=True) la captura y se la
devuelve al LLM como un ToolMessage de error, para que reintente o pida
aclaraciones (criterio "Ciclo de Retorno").
"""
from __future__ import annotations

import asyncio
import unicodedata
from typing import Any, TypedDict

from langchain_core.tools import BaseTool, ToolException, tool
from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- #
# "Base de datos" simulada
# --------------------------------------------------------------------------- #


class Cliente(TypedDict):
    cliente_id: int
    nombre: str
    email: str
    ciudad: str


class Item(TypedDict):
    producto: str
    cantidad: int
    precio_unitario: int


class Pedido(TypedDict):
    pedido_id: str
    cliente_id: int
    fecha: str
    estado: str
    items: list[Item]


CLIENTES: dict[int, Cliente] = {
    101: {"cliente_id": 101, "nombre": "Ana Gómez", "email": "ana@example.com", "ciudad": "Córdoba"},
    102: {"cliente_id": 102, "nombre": "Bruno Díaz", "email": "bruno.d@example.com", "ciudad": "Rosario"},
    103: {"cliente_id": 103, "nombre": "Carla Fernández", "email": "carla@example.com", "ciudad": "Mendoza"},
    104: {"cliente_id": 104, "nombre": "Bruno Martínez", "email": "bmartinez@example.com", "ciudad": "La Plata"},
}

PEDIDOS: dict[str, Pedido] = {
    # Cliente 102: 3 pedidos por un total de $14.500 (el ejemplo del enunciado)
    "P-5001": {"pedido_id": "P-5001", "cliente_id": 102, "fecha": "2026-09-03", "estado": "entregado",
               "items": [{"producto": "Mouse inalámbrico", "cantidad": 2, "precio_unitario": 1500},
                         {"producto": "Pad para mouse", "cantidad": 1, "precio_unitario": 1500}]},
    "P-5002": {"pedido_id": "P-5002", "cliente_id": 102, "fecha": "2026-10-15", "estado": "entregado",
               "items": [{"producto": "Cable USB-C", "cantidad": 3, "precio_unitario": 1000}]},
    "P-5003": {"pedido_id": "P-5003", "cliente_id": 102, "fecha": "2026-11-20", "estado": "en camino",
               "items": [{"producto": "Teclado mecánico", "cantidad": 1, "precio_unitario": 7000}]},
    # Cliente 101
    "P-5004": {"pedido_id": "P-5004", "cliente_id": 101, "fecha": "2026-11-02", "estado": "entregado",
               "items": [{"producto": "Monitor 24\"", "cantidad": 1, "precio_unitario": 95000}]},
    # Cliente 103
    "P-5005": {"pedido_id": "P-5005", "cliente_id": 103, "fecha": "2026-08-11", "estado": "entregado",
               "items": [{"producto": "Auriculares Bluetooth", "cantidad": 1, "precio_unitario": 22000}]},
    "P-5006": {"pedido_id": "P-5006", "cliente_id": 103, "fecha": "2026-10-28", "estado": "entregado",
               "items": [{"producto": "Notebook 14\"", "cantidad": 1, "precio_unitario": 650000},
                         {"producto": "Funda para notebook", "cantidad": 1, "precio_unitario": 18000}]},
}

# Simulación de una falla transitoria de la base (ej. timeout): la PRIMERA
# consulta de pedidos de estos clientes falla; la segunda funciona. Sirve para
# demostrar que el agente reintenta ante un error de herramienta.
CLIENTES_CON_FALLA_TRANSITORIA: set[int] = {103}
_fallas_pendientes: set[int] = set(CLIENTES_CON_FALLA_TRANSITORIA)

LATENCIA_DB_SEG: float = 0.05  # simula I/O de red (por eso las tools son async)


def reset_db_state() -> None:
    """Restaura las fallas simuladas (útil para tests y demos repetibles)."""
    _fallas_pendientes.clear()
    _fallas_pendientes.update(CLIENTES_CON_FALLA_TRANSITORIA)


def _normalizar(texto: str) -> str:
    sin_tildes = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return sin_tildes.lower().strip()


def _total_pedido(pedido: Pedido) -> int:
    return sum(i["cantidad"] * i["precio_unitario"] for i in pedido["items"])


# --------------------------------------------------------------------------- #
# Esquemas de entrada (Pydantic valida lo que manda el LLM antes de ejecutar)
# --------------------------------------------------------------------------- #


class BuscarClienteInput(BaseModel):
    nombre: str = Field(
        min_length=2,
        description="Nombre, apellido o nombre completo del cliente (ej. 'Carla', 'Díaz').",
    )


class BuscarPedidosInput(BaseModel):
    cliente_id: int = Field(description="ID numérico del cliente (ej. 102).")


class DetallePedidoInput(BaseModel):
    pedido_id: str = Field(description="ID del pedido con formato 'P-XXXX' (ej. 'P-5003').")


# --------------------------------------------------------------------------- #
# Herramientas
# --------------------------------------------------------------------------- #


@tool(args_schema=BuscarClienteInput)
async def buscar_cliente(nombre: str) -> dict[str, Any]:
    """Busca clientes de la tienda TechStore por nombre y devuelve sus datos (incluido el cliente_id).

    Usala cuando el usuario mencione a un cliente por su NOMBRE o APELLIDO y necesites su
    cliente_id para consultar pedidos. La búsqueda es parcial y no distingue tildes ni mayúsculas.

    Devuelve {"coincidencias": [ {cliente_id, nombre, email, ciudad}, ... ]}.
    Si hay MÁS DE UNA coincidencia, NO elijas una al azar: preguntale al usuario a cuál se refiere.
    Si no hay coincidencias, se informa un error.
    """
    await asyncio.sleep(LATENCIA_DB_SEG)
    buscado = _normalizar(nombre)
    coincidencias = [c for c in CLIENTES.values() if buscado in _normalizar(c["nombre"])]
    if not coincidencias:
        raise ToolException(
            f"No existe ningún cliente cuyo nombre contenga '{nombre}'. "
            "Verificá la ortografía o pedile al usuario el nombre completo o el ID del cliente."
        )
    return {"coincidencias": coincidencias}


@tool(args_schema=BuscarPedidosInput)
async def buscar_pedidos(cliente_id: int) -> dict[str, Any]:
    """Consulta en la base de datos de TechStore todos los pedidos de un cliente, dado su cliente_id.

    Usala para responder cuántos pedidos hizo un cliente, cuánto gastó en total, cuál fue
    su último pedido o su pedido más caro. Requiere el cliente_id numérico: si solo tenés
    el nombre, primero usá `buscar_cliente`.

    Devuelve {"cliente_id", "pedidos" (cantidad), "total" (en pesos, suma de todos los pedidos),
    "lista": [{pedido_id, fecha (YYYY-MM-DD), estado, total}, ...]} ordenada de más antiguo a
    más reciente. NO incluye los productos: para eso usá `detalle_pedido`.

    Puede fallar con un error TRANSITORIO de la base de datos (timeout); en ese caso
    reintentá la misma consulta una vez antes de rendirte.
    """
    await asyncio.sleep(LATENCIA_DB_SEG)
    if cliente_id not in CLIENTES:
        raise ToolException(
            f"El cliente_id {cliente_id} no existe. IDs válidos: {sorted(CLIENTES)}. "
            "Si el usuario dio un nombre, usá buscar_cliente para obtener el ID correcto."
        )
    if cliente_id in _fallas_pendientes:
        _fallas_pendientes.discard(cliente_id)
        raise ToolException(
            "Error transitorio: timeout al consultar la base de pedidos. Reintentá la consulta."
        )
    pedidos = sorted(
        (p for p in PEDIDOS.values() if p["cliente_id"] == cliente_id),
        key=lambda p: p["fecha"],
    )
    lista = [
        {"pedido_id": p["pedido_id"], "fecha": p["fecha"], "estado": p["estado"], "total": _total_pedido(p)}
        for p in pedidos
    ]
    return {
        "cliente_id": cliente_id,
        "pedidos": len(lista),
        "total": sum(p["total"] for p in lista),
        "lista": lista,
    }


@tool(args_schema=DetallePedidoInput)
async def detalle_pedido(pedido_id: str) -> dict[str, Any]:
    """Devuelve el detalle completo de UN pedido de TechStore: productos, cantidades, precios, fecha y estado de envío.

    Usala cuando el usuario pregunte QUÉ compró en un pedido concreto o en qué estado está
    su envío. Necesita el pedido_id con formato 'P-XXXX' (lo obtenés con `buscar_pedidos`).

    Devuelve {pedido_id, cliente_id, fecha, estado, items: [{producto, cantidad, precio_unitario}], total}.
    """
    await asyncio.sleep(LATENCIA_DB_SEG)
    clave = pedido_id.strip().upper()
    pedido = PEDIDOS.get(clave)
    if pedido is None:
        raise ToolException(
            f"No existe el pedido '{pedido_id}'. El formato correcto es 'P-XXXX' (ej. 'P-5003'). "
            "Si no conocés el ID, obtenelo primero con buscar_pedidos."
        )
    return {**pedido, "total": _total_pedido(pedido)}


TOOLS: list[BaseTool] = [buscar_cliente, buscar_pedidos, detalle_pedido]
