"""Main orchestrator for the notification management system.

This module coordinates the entire workflow, from loading and parsing PDF files
(via parallel or sequential parsers) to extracting and classifying judicial
resolutions using the notifications manager.
"""

from typing import Never
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer, Command, Send, StateSnapshot

from schemas.common import GraphErrors
from schemas.doc2rulings import Doc2RulingsState
from schemas.graph import GraphState
from schemas.pdf2doc import PDF2DocState
from subgraphs.doc2rulings import build_doc2ruling_parser
from subgraphs.pdf2doc import build_pdf2doc_loader
from utils.helpers import PDF_DIR, FileMetadata, find_files
from utils.rich import ask, con, rprint

load_dotenv()

pdf2doc: CompiledStateGraph = build_pdf2doc_loader(checkpointer=MemorySaver())
doc2ruling: CompiledStateGraph = build_doc2ruling_parser(checkpointer=MemorySaver())


def send_to_pdf2doc(state: GraphState) -> list[Send] | Command:
  """Parallelizes the conversion of PDF files to documents based on the number of PDF files.

  Args:
    state: The current state of the graph.

  Returns:
    list[Send]: A list of `Send` objects to be sent to the pdf2doc subgraph.
  """
  try:
    files: list[FileMetadata] = find_files(state.dir_path)
    return [Send(node="pdf2doc", arg=PDF2DocState(file_metadata=file)) for file in files]

  except Exception as e:
    return Command(
      update={"errors": (GraphErrors(node="send_to_pdf2doc", error_msg=str(e)),)},
      goto=END,
    )


def sync_state(state: GraphState) -> dict[Never, Never]:
  """Synchronization barrier to consolidate parallel processing results.

  When executed, it ensures that all nodes being executed in parallel have finished updating
  the main graph state.

  Args:
    state: The current state of the graph.

  Returns:
    dict[Never, Never]: An empty dictionary to signal no state updates.
  """
  return {}


def send_to_doc2ruling_parser(state: GraphState) -> list[Send] | Command:
  """Parallelizes the parsing of court notifications based on the number of documents.

  Args:
    state: The current state of the graph.

  Returns:
    list[Send]: A list of `Send` objects to be sent to the doc2ruling subgraph.
  """
  if state.loaded_docs is None:
    return Command(
      update={
        "errors": (
          GraphErrors(
            node="send_to_doc2ruling_parser",
            error_msg='AttributeError: no `"loaded_docs"` in state',
          ),
        ),
      },
      goto=END,
    )

  return [Send(node="doc2ruling", arg=Doc2RulingsState(document=doc)) for doc in state.loaded_docs]


# COMPILE GRAPH
def build_graph(checkpointer: Checkpointer = None) -> CompiledStateGraph:
  """Constructs and compiles the state graph for parsing and managing court rulings.

  Args:
    checkpointer (Checkpointer): A checkpoint saver object or flag.
      - If provided, this `Checkpointer` serves as a fully versioned "short-term memory" for the graph,
        allowing it to be paused, resumed, and replayed from any point.
      - If `None`, it may inherit the parent graph's checkpointer when used as a subgraph.
      - If `False`, it will not use or inherit any checkpointer.

  Returns:
    The compiled graph (`CompiledStateGraph`) ready for execution.
  """

  graph: StateGraph = StateGraph(GraphState)

  # Nodes
  graph.add_node("pdf2doc", pdf2doc)
  graph.add_node("sync_state_1", sync_state, defer=True)
  graph.add_node("doc2ruling", doc2ruling)
  graph.add_node("sync_state_2", sync_state, defer=True)

  # Edges
  graph.add_conditional_edges(source=START, path=send_to_pdf2doc, path_map=["pdf2doc"])
  graph.add_edge("pdf2doc", "sync_state_1")
  graph.add_edge("sync_state_1", END)

  # graph.add_conditional_edges(
  #   source="sync_state_1", path=send_to_doc2ruling_parser, path_map=["doc2ruling"]
  # )
  # graph.add_edge("doc2ruling", "sync_state_2")
  # graph.add_edge("sync_state_2", END)

  # Compile
  return graph.compile(checkpointer=checkpointer)


if __name__ == "__main__":
  graph: CompiledStateGraph = build_graph(checkpointer=MemorySaver())
  kickoff_state: GraphState = GraphState(dir_path=PDF_DIR)
  config: RunnableConfig = RunnableConfig(configurable={"thread_id": str(uuid4())[:5]})

  for event in graph.stream(kickoff_state, config=config, stream_mode="updates", subgraphs=True):
    # rprint(f"{event}\n\n")
    pass

  snapshot: StateSnapshot = graph.get_state(config, subgraphs=True)

  ask4docs: str = "\n\n\n\n[bold yellow]> SHOW LOADED DOCS?[/]"
  if (
    ask(case_sensitive=False, choices=["Y", "N"], console=con, default="Y", prompt=ask4docs) == "Y"
  ):
    loaded_docs = snapshot.values.get("loaded_docs", [])
    rprint(f"\n\n[bold sea_green1]> LOADED:[/] {len(loaded_docs)}")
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
        f"\n[bold light_coral]> DOC N°:[/] [bold grey74]{i}[/]",
        f"\n[bold sky_blue2]> METADATA:[/] [grey74]{d.metadata['title']}[/]",
        f"\n[bold yellow]> CONTENT:[/]\n[grey74]{d.page_content}[/]",
        f"\n\n[bold cyan]{'===' * 15}[/]",
      )

  ask4rulings: str = "\n\n\n\n[bold yellow]> SHOW COURT RULINGS?[/]"
  if (
    ask(case_sensitive=False, choices=["Y", "N"], console=con, default="Y", prompt=ask4rulings)
    == "Y"
  ):
    court_rulings = snapshot.values.get("court_rulings", [])
    rprint(f"\n\n[bold sky_blue2]> COURT RULINGS:[/] {len(court_rulings)}")
    for i, ruling in enumerate(court_rulings):
      rprint(
        f"\n[bold light_coral]> RULING N°:[/] [bold grey74]{i}[/]",
        ruling,
        f"\n\n[bold cyan]{'===' * 15}[/]",
      )

  rprint(f"\n\n[bold cyan]{'===' * 15}[/]\n\n[bold sea_green1]SNAPSHOT:[/]\n", snapshot.values)
