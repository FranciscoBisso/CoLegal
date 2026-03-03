"""Subgraph for parsing court rulings.

This module contains the logic for processing individual court documents,
extracting relevant legal resolutions, and classifying their nature.
"""

from typing import Literal

from langchain_core.runnables import Runnable
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer, Command

from schemas.doc2rulings import DespachoJudicialBase, Doc2RulingsState
from utils import select_llm


def parse_ruling(state: Doc2RulingsState):
  """Parses the court ruling to extract metadata and body content.

  Args:
    state: Current subgraph state containing the document text.
  """
  st_llm: Runnable = select_llm("gmn25flash").with_structured_output(DespachoJudicialBase)

  output = st_llm.invoke(state.document.page_content)

  return {"parsed_court_rulings": output} if isinstance(output, DespachoJudicialBase) else {}


def extract_court_resolutions(state: Doc2RulingsState):
  """Identifies and extracts individual resolutions from the ruling text.

  Args:
    state: Current subgraph state.
  """
  pass


def classify_resolution_nature(state: Doc2RulingsState):
  """Classifies the legal nature of the extracted court resolutions.

  Args:
    state: Current subgraph state.
  """
  pass


def update_parent_state(state: Doc2RulingsState) -> Command:
  """Updates the parent graph state with the parsed ruling results.

  Ensures the fan-out/fan-in in the main graph works correctly by updating the common lists.

  Args:
    state: Current subgraph state with processed findings.

  Returns:
    A `Command` object targeting the parent graph with state updates.
  """
  update_key: Literal["court_rulings"] = "court_rulings"

  return Command(update={update_key: [state.parsed_court_rulings]}, graph=Command.PARENT)


def build_doc2ruling_parser(checkpointer: Checkpointer = None) -> CompiledStateGraph:
  """Constructs and compiles the state graph for court ruling parsing.

  Args:
    checkpointer: Optional persistence layer for the graph state.

  Returns:
    A compiled LangGraph instance ready for execution.
  """
  graph: StateGraph[Doc2RulingsState] = StateGraph(Doc2RulingsState)

  # Nodes
  graph.add_node(parse_ruling)
  graph.add_node(extract_court_resolutions)
  graph.add_node(classify_resolution_nature)
  graph.add_node(update_parent_state)

  # Edges
  graph.add_edge(START, "parse_ruling")
  graph.add_edge("parse_ruling", "extract_court_resolutions")
  graph.add_edge("extract_court_resolutions", "classify_resolution_nature")
  graph.add_edge("classify_resolution_nature", "update_parent_state")
  graph.add_edge("update_parent_state", END)

  # Compile
  return graph.compile(checkpointer=checkpointer)
