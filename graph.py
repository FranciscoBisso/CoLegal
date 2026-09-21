"""Main orchestrator for the notification management system.

This module coordinates the entire workflow, from loading and parsing PDF files (via parallel or sequential parsers)\
 to extracting and classifying judicial resolutions using the notifications manager.
"""

from typing import Never

from langchain_core.runnables import RunnableConfig
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer, Command, N, Send

from schemas.doc2rulings import Doc2RulingsState
from schemas.graph import GraphState
from schemas.pdf2doc import PDF2DocState
from subgraphs.doc2rulings import build_doc2ruling_parser
from subgraphs.pdf2doc import build_pdf2doc_loader
from utils.helpers import FileMetadata, dispatch_error, find_files

doc2ruling: CompiledStateGraph[Doc2RulingsState] = build_doc2ruling_parser(checkpointer=True)
pdf2doc: CompiledStateGraph[PDF2DocState] = build_pdf2doc_loader(checkpointer=True)


def send_to_pdf2doc(state: GraphState, config: RunnableConfig) -> list[Send] | Command[N]:
  """Orchestrates parallel PDF processing by triggering the `pdf2doc` subgraph for each file.

  Scans the directory for PDF files. Then, uses the `Send` mechanism to initiate independent, concurrent processing threads.
  If no files are found or an error occurs, it redirects to the end of the graph.

  Args:
    state: The current master graph state containing the directory path.
    config: The configuration for the runnable.

  Returns:
    A list of `Send` objects targeting the `pdf2doc` node, or a `Command` for errors (`GraphError`).
  """
  try:
    # files: list[FileMetadata] = find_files(state.dir_path) # noqa: ERA001
    files: list[FileMetadata] = [f for f in find_files(state.dir_path) if f.name == "RES 04-04-2024 - DILIGENCIA PRELIMINAR.pdf"]

    return [Send(node="pdf2doc", arg=PDF2DocState(file_metadata=file)) for file in files]

  except ValueError as e:
    return dispatch_error(config=config, error=e, goto=END)


def sync_state(state: GraphState, config: RunnableConfig) -> dict[Never, Never]:  # noqa: ARG001
  """Serves as a synchronization barrier for parallel processing nodes.

  Ensures that all concurrent branches initiated by a previous fan-out (like `send_to_pdf2doc`)
  have completed their updates to the main state before the graph proceeds.

  Args:
    state: The current master graph state.
    config: The configuration for the runnable.

  Returns:
    An empty dictionary signaling no additional state updates are required.
  """
  return {}


def send_to_doc2ruling_parser(state: GraphState, config: RunnableConfig) -> list[Send] | Command[N]:
  """Triggers parallel extraction of court rulings from loaded documents.

  Uses the `Send` mechanism to process each previously loaded document through the `doc2ruling` subgraph.
  If no documents were successfully loaded, it terminates the graph with an error.

  Args:
    state: The current master graph state containing processed documents.
    config: The configuration for the runnable.

  Returns:
    A list of `Send` objects targeting the `doc2ruling` node, or a `Command` for errors (`GraphError`).
  """
  if not state.loaded_docs:
    return dispatch_error(config=config, error=AttributeError("No `state.loaded_docs`"), goto=END)

  return [Send(node="doc2ruling", arg=Doc2RulingsState(document=doc)) for doc in state.loaded_docs]


# COMPILE GRAPH
def build_graph(checkpointer: Checkpointer = None) -> CompiledStateGraph[GraphState]:
  """Constructs and compiles the master `StateGraph` for the notification system.

  Coordinates the end-to-end workflow:
    - PDF-to-Markdown conversion
    - Markdown-to-Rulings extraction
  both using parallelized fan-out strategies.

  Args:
    checkpointer: Optional versioned memory for the graph persistence. Defaults to `None`.

  Returns:
    The compiled master graph (`CompiledStateGraph`) ready for execution.
  """
  graph: StateGraph[GraphState] = StateGraph(GraphState)

  # Nodes
  graph.add_node("pdf2doc", pdf2doc)
  graph.add_node("sync_loads", sync_state, defer=True)
  graph.add_node("doc2ruling", doc2ruling)
  graph.add_node("sync_rulings", sync_state, defer=True)

  # Edges
  graph.add_conditional_edges(source=START, path=send_to_pdf2doc, path_map=["pdf2doc"])
  graph.add_edge("pdf2doc", "sync_loads")
  graph.add_conditional_edges(source="sync_loads", path=send_to_doc2ruling_parser, path_map=["doc2ruling"])
  graph.add_edge("doc2ruling", "sync_rulings")
  graph.add_edge("sync_rulings", END)

  # Compile
  return graph.compile(checkpointer=checkpointer)
