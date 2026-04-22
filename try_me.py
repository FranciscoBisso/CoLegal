"""TUI to test the graph.

---
# ? NOTA: JsonPlusSerializer -> Configura el checkpointer para permitir la deserialización de tipos personalizados. Para mejorar la seguridad y evitar la ejecución de código arbitrario, LangGraph está migrando hacia un modelo donde solo se permite deserializar tipos que hayan sido autorizados explícitamente. Por defecto, esto incluye primitivos de Python y de LangChain, pero no tus modelos de Pydantic o clases personalizadas dentro de tus carpetas de schemas.
---
"""

import random
from typing import Any, Literal
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import StateSnapshot

from graph import build_graph
from schemas.doc2rulings import DespachoJudicialProcesado, ResolucionClasificada, SilogismoJuridico
from schemas.graph import GraphState
from schemas.shared import GraphError
from utils.helpers import PDF_DIR
from utils.rich import ask, con, rprint

load_dotenv()
COLORS: list[str] = ["light_coral", "sky_blue2", "orange1", "sea_green1"]
type StreamModeValue = Literal[
  "values", "updates", "checkpoints", "tasks", "debug", "messages", "custom"
]
type StreamMode = StreamModeValue | list[StreamModeValue]


checkpointer = MemorySaver(
  serde=JsonPlusSerializer(
    allowed_msgpack_modules=[
      DespachoJudicialProcesado,
      ResolucionClasificada,
      SilogismoJuridico,
      GraphError,
    ]
  )
)

graph: CompiledStateGraph = build_graph(checkpointer=checkpointer)
kickoff_state: GraphState = GraphState(dir_path=PDF_DIR)
config: RunnableConfig = RunnableConfig(configurable={"thread_id": str(uuid4())}, tags=["parent"])


def run_graph(
  graph: CompiledStateGraph,
  initial_state: GraphState,
  config: RunnableConfig,
  stream_mode: StreamMode | None = None,
  subgraphs: bool = True,
) -> StateSnapshot:
  for event in graph.stream(
    input=initial_state, config=config, stream_mode=stream_mode, subgraphs=subgraphs, version="v2"
  ):
    if event["type"] == "custom":
      rprint(f"\t[italic grey58]{event['data']['action']}[/]")

  return graph.get_state(config, subgraphs=subgraphs)


if __name__ == "__main__":
  snapshot: StateSnapshot = run_graph(
    graph, kickoff_state, config, stream_mode=["updates", "custom"], subgraphs=True
  )
  values: dict[str, Any] | Any = snapshot.values

  if not values:
    raise ValueError("No values in snapshot")
  if not isinstance(values, dict):
    raise KeyError("Unexpected type for `snapshot.values`")

  for key in list(values.keys()):
    ask4key: str = ask(
      case_sensitive=False,
      choices=["y", "n"],
      console=con,
      prompt=f"\n\n[bold yellow]> DO YOU WANT TO SEE {key.upper()}?[/]",
    )
    if ask4key.lower() == "y":
      rprint(
        f"[bold {random.choice(COLORS)}]{key.upper()}[/]:",
        values[key],
        f"\n\n[bold cyan]{'===' * 15}[/]",
      )

  ask4snapshot: str = ask(
    case_sensitive=False,
    choices=["y", "n"],
    console=con,
    prompt="\n\n[bold yellow]> SHOW SNAPSHOT'S REMAINING KEYS?[/]",
  )
  if ask4snapshot.lower() == "y":
    for key in snapshot._asdict().keys():
      if key != "values":
        rprint(f"\n\n[bold {random.choice(COLORS)}]{key.upper()}[/]:", snapshot._asdict()[key])
