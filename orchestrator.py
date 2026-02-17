"""Main orchestrator for the notification management system.

This module coordinates the entire workflow, from loading and parsing PDF files
(via parallel or sequential parsers) to extracting and classifying judicial
resolutions using the notifications manager.
"""

from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import StateSnapshot

from pdf_parser_with_parallelization import build_parser_graph
from schemas.orchestrator_schemas import GraphState
from tc_notifications_handler import build_manager_graph
from utils import PDF_DIR, rprint

load_dotenv()


parser_graph: CompiledStateGraph = build_parser_graph()
manager_graph: CompiledStateGraph = build_manager_graph()


# COMPILE GRAPH
def build_orchestrator_graph() -> CompiledStateGraph:
  """Constructs and compiles the state graph for parsing and managing notifications.

  Returns:
          The compiled graph (`CompiledStateGraph`) ready for execution.
  """
  graph: StateGraph = StateGraph(GraphState)
  # Nodes
  graph.add_node(parser_graph)
  graph.add_node(manager_graph)

  # Edges
  graph.add_edge(START, "parser_graph")
  graph.add_edge("parser_graph", "manager_graph")
  graph.add_edge("manager_graph", END)
  # Compile
  return graph.compile(checkpointer=MemorySaver(), name="orchestrator_graph")


if __name__ == "__main__":
  orchestrator_graph: CompiledStateGraph = build_orchestrator_graph()

  kickoff_state: GraphState = GraphState(dir_path=PDF_DIR)
  config: RunnableConfig = RunnableConfig(configurable={"thread_id": str(uuid4())[:5]})

  for event in orchestrator_graph.stream(kickoff_state, config=config, stream_mode="updates", subgraphs=True):
    rprint(f"{event}\n\n")

  snapshot: StateSnapshot = orchestrator_graph.get_state(config)
  rprint(f"\n\n[bold cyan]{'===' * 15}[/]\n\n[bold sea_green1]SNAPSHOT:[/]\n", snapshot.values)
