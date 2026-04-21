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

  for event in graph.stream(
    kickoff_state,
    config=config,
    stream_mode=["updates", "custom"],
    subgraphs=True,
    version="v2",
  ):
    rprint(f"{event}\n\n")
    # pass

  snapshot: StateSnapshot = graph.get_state(config, subgraphs=True)
  values: dict[str, Any] | Any = snapshot.values
  # rprint(f"\n\n\n\n[bold cyan]{'===' * 15}[/]\n\n[bold sea_green1]SNAPSHOT:[/]\n", values)

  if not isinstance(values, dict):
    raise KeyError("[bold red]No values in snapshot or unexpected type[/]")

  for key in list(values.keys()):
    ask4key: str = ask(
      case_sensitive=False,
      choices=["y", "n"],
      console=con,
      prompt=f"\n\n[bold yellow]> DO YOU WANT TO SEE {key.upper()}?[/]",
    )
    if ask4key.lower() == "y":
      rprint(
        f"[bold {random.choice(['light_coral', 'sky_blue2', 'orange1', 'sea_green1'])}]{key.upper()}[/]:",
        values[key],
        f"\n\n[bold cyan]{'===' * 15}[/]",
      )

  ask4snapshot: str = ask(
    case_sensitive=False,
    choices=["y", "n"],
    console=con,
    prompt="\n\n[bold yellow]> SHOW FULL SNAPSHOT?[/]",
  )
  if ask4snapshot.lower() == "y":
    rprint("\n\n\n\n[bold sea_green1]SNAPSHOT:[/]", justify="center")
    rprint(snapshot)
