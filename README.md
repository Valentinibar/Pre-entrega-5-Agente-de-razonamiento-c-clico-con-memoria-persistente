# Pre-entrega 5 · Agente de razonamiento cíclico con memoria persistente

Agente **ReAct** construido con **LangGraph** + **Claude (Anthropic)** que atiende consultas sobre
la base de datos (simulada) de una tienda online. El agente:

- **decide solo** qué herramienta usar y cuándo (sin `if/else` sobre el prompt): `bind_tools` + `tools_condition`;
- **encadena varias herramientas** hasta tener la respuesta (razonamiento multi-paso);
- **reintenta** cuando una herramienta falla y **pide aclaraciones** cuando la información es ambigua;
- **recuerda la conversación** por `thread_id` gracias a un checkpointer **SQLite**, incluso tras reiniciar el proceso;
- corre de forma **100% asíncrona** (`asyncio`, nodos y herramientas `async`), con Python 3.12 y type hints.

## Arquitectura

```mermaid
graph TD;
	__start__([START]) --> agent;
	agent(agent<br/><small>Claude + bind_tools</small>) -.->|tools_condition: hay tool_calls| tools;
	agent -.->|tools_condition: respuesta final| __end__([END]);
	tools(tools<br/><small>ToolNode: buscar_cliente, buscar_pedidos, detalle_pedido</small>) --> agent;
```

```
 HumanMessage ──► agent (Claude razona) ──► ¿pidió herramientas? ── no ──► END (respuesta)
                     ▲                          │ sí
                     │                          ▼
                     └──── ToolMessage ◄── tools (ejecuta; si falla, devuelve el error como mensaje)

 Cada paso se guarda en SQLite (AsyncSqliteSaver) bajo el thread_id → memoria entre turnos y entre ejecuciones.
```

| Concepto del módulo | Dónde está |
|---|---|
| **Estado** que hereda de `MessagesState` (reducer `add_messages`) | `graph.py` → `AgentState` |
| **Nodo del modelo** (LLM con `bind_tools`) | `graph.py` → `agent()` |
| **Nodo de herramientas** (`ToolNode`) | `graph.py` → `tools_node` |
| **Arista condicional** `tools_condition` + arista de retorno (ciclo) | `graph.py` → `build_graph()` |
| **Herramientas** con `@tool`, docstrings descriptivos y esquemas Pydantic | `tools.py` |
| **Persistencia** `SqliteSaver` (variante async) + `thread_id` | `main.py` → `open_agent()` / `run_config()` |
| **`recursion_limit`** (tope anti bucles infinitos) | `config.py` / `main.py` → `run_config()` |
| **Estado sucio**: recorte del historial que se envía al LLM | `graph.py` → `_recortar_historial()` |
| **Traza ReAct** (`.json` + `.log`) | `react_trace.py` → `traces/` |

## Estructura

| Archivo | Qué hace |
|---|---|
| `config.py` | Lee `.env` y centraliza parámetros (modelo, `recursion_limit`, ruta de la base SQLite, tope de historial). |
| `tools.py` | **Fase 1 · contrato de herramientas.** Base de datos simulada de TechStore y 3 herramientas `async` con `@tool`. |
| `graph.py` | **Fase 2 · estado y grafo.** `AgentState(MessagesState)`, nodo `agent`, `ToolNode`, `tools_condition`, compilación con checkpointer. |
| `main.py` | **Fase 3 · persistencia** y ejecución: `demo` (escenarios de prueba), `chat` (interactivo) e `history` (lee SQLite). |
| `react_trace.py` | Convierte el stream del grafo en la traza Razonamiento → Acción → Observación → Respuesta. |
| `traces/traza_react.json` / `.log` | **Traza real** de una ejecución de la demo (entregable). |
| `tests/test_agent.py` | Tests offline (sin API key) con un LLM simulado. |

### Herramientas

| Herramienta | Simula | Errores que puede devolver |
|---|---|---|
| `buscar_cliente(nombre)` | `SELECT` de clientes por nombre (sin distinguir tildes) | sin coincidencias; si hay **varias**, el docstring le indica al LLM que **pida aclaración** |
| `buscar_pedidos(cliente_id)` | pedidos de un cliente: cantidad, total, lista ordenada por fecha | `cliente_id` inexistente; **timeout transitorio** simulado (cliente 103) para demostrar el **reintento** |
| `detalle_pedido(pedido_id)` | productos, cantidades y estado de envío de un pedido | pedido inexistente / formato inválido |

Las herramientas lanzan `ToolException`; el `ToolNode` la captura y se la devuelve a Claude como un
`ToolMessage` con `status="error"`. El grafo **no se rompe**: el LLM lee el error y decide si reintentar,
usar otra herramienta o preguntarle al usuario (criterio *Ciclo de Retorno*).

## Cómo levantar el entorno

Requisitos: **Python 3.12+** y una API key de Anthropic.

```bash
# 1. Entorno virtual + dependencias
python -m venv .venv
# Windows:            .venv\Scripts\activate
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt

# 2. Variables de entorno (la API key NUNCA va en el código ni en el repo)
cp .env.example .env        # en Windows: copy .env.example .env
#   y completar ANTHROPIC_API_KEY=...

# 3. Correr la prueba de ejecución (genera traces/traza_react.json y .log)
python main.py demo

# 4. Chat interactivo con memoria persistente
python main.py chat --thread mi-sesion
#   cerrá el programa, volvé a abrirlo con el MISMO --thread y el agente recuerda la conversación

# 5. Ver el historial guardado en SQLite para un thread
python main.py history --thread demo-cliente-102

# 6. Tests (offline, no consumen API)
pytest
```

Variables opcionales (`.env.example`): `LLM_MODEL` (por defecto `claude-haiku-5-5`), `LLM_MAX_TOKENS`,
`RECURSION_LIMIT` (por defecto 12), `MAX_HISTORY_MESSAGES` (40), `CHECKPOINT_DB` (`data/checkpoints.sqlite`).

## Prueba de ejecución (`python main.py demo`)

La traza completa está en [`traces/traza_react.log`](traces/traza_react.log) y en formato estructurado en
[`traces/traza_react.json`](traces/traza_react.json). Resumen:

| Escenario | `thread_id` | Qué demuestra | Llamadas a herramientas |
|---|---|---|---|
| 1. "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?" | `demo-cliente-102` | El ejemplo del enunciado | 1 |
| 2. "¿Qué productos compró Carla Fernández en su pedido más caro y cuánto pagó?" | `demo-multipaso-carla` | **Multi-paso** + **reintento** ante error | **4** (`buscar_cliente` → `buscar_pedidos` ✗ → `buscar_pedidos` ✓ → `detalle_pedido`) |
| 3. "¿Cuánto gastó Bruno en total?" → "El de Rosario." | `demo-aclaracion-bruno` | **Pide aclaración** ante 2 coincidencias y la usa en el turno siguiente | 1 + 1 |
| 4. "¿y el último?" | `demo-cliente-102` | **Memoria persistente**: se cierra la conexión, se recrea el grafo y el contexto se recupera de SQLite | 0 (responde con lo que recuerda) |

Extracto del escenario 2 (razonamiento cíclico):

```
[thread_id=demo-multipaso-carla] Usuario: "¿Qué productos compró Carla Fernández en su pedido más caro y cuánto pagó?"
  → El agente decide usar la herramienta: buscar_cliente(nombre='Carla Fernández')
  → La herramienta devuelve: {"coincidencias": [{"cliente_id": 103, "nombre": "Carla Fernández", ...}]}
  → El agente decide usar la herramienta: buscar_pedidos(cliente_id=103)
  → La herramienta devuelve ERROR: "ERROR de la herramienta: Error transitorio: timeout al consultar la base de pedidos. Reintentá la consulta."
  → El agente decide usar la herramienta: buscar_pedidos(cliente_id=103)
  → La herramienta devuelve: {"cliente_id": 103, "pedidos": 2, "total": 690000, "lista": [... "P-5006" ... 668000]}
  → El agente decide usar la herramienta: detalle_pedido(pedido_id='P-5006')
  → La herramienta devuelve: {"pedido_id": "P-5006", "items": [{"producto": "Notebook 14\"", ...}, {"producto": "Funda para notebook", ...}], "total": 668000}
  → El agente razona: no necesita más herramientas → responde.
  Respuesta: "Carla Fernández tiene dos pedidos. Su pedido más caro es el P-5006 ... Total pagado: $668.000."
```

Y la memoria entre turnos (escenario 1 + 4, mismo `thread_id`):

```
[thread_id=demo-cliente-102] Usuario: "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?"
  → El agente decide usar la herramienta: buscar_pedidos(cliente_id=102)
  → La herramienta devuelve: {"cliente_id": 102, "pedidos": 3, "total": 14500, ...}
  Respuesta: "El cliente 102 tuvo 3 pedidos, por un total de $14.500."
... (se cierra el checkpointer y se crea un grafo nuevo) ...
[thread_id=demo-cliente-102] Usuario: "¿y el último?"
  Respuesta: "El último pedido del cliente 102 es el P-5003, del 20/11/2026, por $7.000. Está en camino."
```

## Decisiones de diseño

- **`AsyncSqliteSaver` en vez de `SqliteSaver`.** Es la versión asíncrona del mismo checkpointer
  (paquete `langgraph-checkpoint-sqlite`, misma base y mismas tablas). Como el grafo se ejecuta con
  `ainvoke`/`astream`, el `SqliteSaver` síncrono bloquearía el event loop; el async es el que corresponde.
- **`recursion_limit = 12`.** Cada vuelta agente→tools consume 2 pasos del grafo; 12 alcanza para el
  escenario más largo (4 llamadas) y corta cualquier bucle antes de generar costos. Si se supera,
  `GraphRecursionError` se captura y queda anotado en la traza (hay un test que lo verifica).
- **Errores como mensajes, no como excepciones.** `ToolNode(handle_tool_errors=...)` convierte la excepción
  en un `ToolMessage` de error, que es lo que le permite al LLM reintentar o pedir aclaraciones.
- **Estado sucio.** El checkpoint guarda el historial completo, pero al LLM solo se le envían los últimos
  `MAX_HISTORY_MESSAGES` mensajes con `trim_messages(start_on="human")`, que nunca separa un `tool_call`
  de su resultado.
- **Estado liviano.** `AgentState` solo contiene los mensajes; el LLM y la conexión SQLite viven fuera del
  estado (buena práctica del módulo).
- **Docstrings como contrato.** Cada herramienta dice cuándo usarla, qué devuelve, qué hacer si hay varias
  coincidencias y cuándo reintentar: así el LLM elige la herramienta correcta sin lógica manual.
- **Modelo.** `claude-haiku-5-5` (rápido y barato para tool calling); se cambia con `LLM_MODEL`.

## Seguridad de credenciales

- La API key se lee de `ANTHROPIC_API_KEY` (archivo `.env`, cargado con `python-dotenv`).
- `.env` y la base `data/*.sqlite` están en `.gitignore`; en el repo solo se sube `.env.example`.
