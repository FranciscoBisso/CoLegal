import random
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import StateSnapshot

from graph import build_graph
from schemas.graph import GraphState
from utils.helpers import PDF_DIR
from utils.rich import ask, con, rprint

load_dotenv()

if __name__ == "__main__":
  graph: CompiledStateGraph = build_graph(checkpointer=MemorySaver())
  kickoff_state: GraphState = GraphState(dir_path=PDF_DIR)
  config: RunnableConfig = RunnableConfig(configurable={"thread_id": str(uuid4())}, tags=["parent"])

  for event in graph.stream(kickoff_state, config=config, stream_mode="updates", subgraphs=True):
    # rprint(f"{event}\n\n")
    pass

  snapshot: StateSnapshot = graph.get_state(config, subgraphs=True)
  values: dict[str, Any] | Any = snapshot.values
  # rprint(f"\n\n\n\n[bold cyan]{'===' * 15}[/]\n\n[bold sea_green1]SNAPSHOT:[/]\n", values)

  values2show: str = ask(
    case_sensitive=False,
    choices=list(values.keys()),
    console=con,
    prompt="[bold yellow]> WHICH VALUES DO YOU WANT TO SEE? (separate with space)[/]",
  )

  for value in values2show.split(" "):
    rprint(
      f"[bold {random.choice(['light_coral', 'sky_blue2', 'yellow', 'orange1', 'sea_green1'])}]{value.strip().upper()}[/]:",
      values[value.strip()],
      f"\n\n[bold cyan]{'===' * 15}[/]\n\n",
    )
