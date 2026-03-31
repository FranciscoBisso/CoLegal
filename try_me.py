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
  config: RunnableConfig = RunnableConfig(configurable={"thread_id": str(uuid4())[:5]})

  for event in graph.stream(kickoff_state, config=config, stream_mode="updates", subgraphs=True):
    # rprint(f"{event}\n\n")
    pass

  snapshot: StateSnapshot = graph.get_state(config, subgraphs=True)

  req_docs: str = "\n\n\n\n[bold yellow]> SHOW LOADED DOCS? (Y/N)[/]"
  res_docs: bool = (
    ask(case_sensitive=False, choices=["Y", "N"], console=con, default="Y", prompt=req_docs) == "Y"
  )
  req_orders: str = "[bold yellow]> SHOW COURT ORDERS? (Y/N)[/]"
  res_orders: bool = (
    ask(case_sensitive=False, choices=["Y", "N"], console=con, default="Y", prompt=req_orders)
    == "Y"
  )
  if res_docs:
    loaded_docs = snapshot.values.get("loaded_docs", [])
    rprint(f"\n\n\n\n[bold sea_green1]> LOADED:[/] {len(loaded_docs)}")
    for i, d in enumerate(loaded_docs):
      rprint(
        f"\n[bold light_coral]> DOC N°:[/] [bold grey93]{i}[/]",
        f"\n[bold sky_blue2]> METADATA:[/] [grey93]{d.metadata['title']}[/]",
        f"\n[bold yellow]> CONTENT:[/]\n[grey93]{d.page_content}[/]",
        f"\n\n[bold cyan]{'===' * 15}[/]",
      )

    unloaded_docs = snapshot.values.get("unloaded_docs", [])
    rprint(f"\n\n\n\n[bold red1]> UNLOADED:[/] {len(unloaded_docs)}")
    for i, d in enumerate(unloaded_docs):
      rprint(
        f"\n[bold grey74]{'===' * 15}[/]",
        f"\n\n[bold light_coral]> DOC {i}[/]",
        f"\n[bold sky_blue2]> METADATA:[/] [grey74]{d.metadata['title']}[/]",
        f"\n[bold yellow]> CONTENT:[/]\n[grey74]{d.page_content}[/]",
      )

  if res_orders:
    court_orders = snapshot.values.get("court_orders", [])
    rprint(f"\n\n\n\n[bold sky_blue2]> COURT ORDERS:[/] {len(court_orders)}")
    for i, order in enumerate(court_orders):
      rprint(
        f"\n[bold grey74]{'===' * 15}[/]",
        f"\n\n[bold light_coral]> ORDER {i}[/]",
        order,
      )

  rprint(
    f"\n\n\n\n[bold cyan]{'===' * 15}[/]\n\n[bold sea_green1]SNAPSHOT:[/]\n",
    snapshot.values.get("errors", ()),
    "\n\n",
    snapshot.values.get("court_orders", []),
  )
