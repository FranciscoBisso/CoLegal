"""Subgraph for parsing court rulings.

This module contains the logic for processing individual court documents,
extracting relevant legal resolutions, and classifying their nature.
"""

from pathlib import Path
from typing import Literal

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer, Command

from schemas.common import GraphErrors
from schemas.doc2rulings import DespachoJudicialBase, Doc2RulingsState
from utils.helpers import CWD, load_md_file, select_llm

prompts: Path = CWD / "prompts"


def parse_ruling(state: Doc2RulingsState) -> Command[str] | dict[str, DespachoJudicialBase]:
  """Parses the court ruling to extract metadata and body content.

  Args:
    state: Current subgraph state containing the document text.
  """
  try:
    st_llm: Runnable = select_llm("gmn25flash").with_structured_output(DespachoJudicialBase)
    output = st_llm.invoke(state.document.page_content)

    if not isinstance(output, DespachoJudicialBase):
      return Command(
        goto="update_parent_state",
        update={
          "errors": (
            GraphErrors(
              node="parse_ruling",
              error_msg="❌ TypeError: LLM output is not an instance of `DespachoJudicialBase`",
            ),
          )
        },
      )

    return {"parsed_court_rulings": output}

  except Exception as e:
    return Command(
      goto="update_parent_state",
      update={"errors": (GraphErrors(node="parse_ruling", error_msg=f"❌ Exception: {e}"),)},
    )


def extract_court_resolutions(state: Doc2RulingsState):
  """Identifies and extracts individual resolutions from the ruling text.

  Args:
    state: Current subgraph state.
  """
  if not state.parsed_court_rulings:
    return Command(
      goto="update_parent_state",
      update={
        "errors": (
          GraphErrors(
            node="extract_court_resolutions",
            error_msg="❌ ❌ AttributeError: `state.parsed_court_rulings` not found.",
          ),
        )
      },
    )

  try:
    md_path: Path = prompts / "extract_court_resolution.md"
    prompt: list[AnyMessage] = [
      SystemMessage(content=load_md_file(md_path)),
      HumanMessage(content=state.parsed_court_rulings.cuerpo),
    ]

    st_llm: Runnable = select_llm("gmn25flash").with_structured_output(DespachoJudicialBase)
    output = st_llm.invoke(prompt)

    if not isinstance(output, DespachoJudicialBase):
      return Command(
        goto="update_parent_state",
        update={
          "errors": (
            GraphErrors(
              node="extract_court_resolutions",
              error_msg="❌ TypeError: LLM output is not an instance of `DespachoJudicialBase`",
            ),
          )
        },
      )

    return {"court_resolutions": output}

  except Exception as e:
    return Command(
      goto="update_parent_state",
      update={
        "errors": (
          GraphErrors(
            node="extract_court_resolutions",
            error_msg=f"❌ Exception: {e}",
          ),
        )
      },
    )


def review_court_resolutions_extraction(state: Doc2RulingsState):
  """Reviews the extracted court resolutions and updates them if needed.

  Args:
    state: Current subgraph state.
  """
  if not state.court_resolutions:
    return Command(
      goto="update_parent_state",
      update={
        "errors": (
          GraphErrors(
            node="review_court_resolutions_extraction",
            error_msg="❌ AttributeError: `state.court_resolutions` not found.",
          ),
        )
      },
    )

  try:
    md_path: Path = prompts / "review_extraction.md"
    prompt: list[AnyMessage] = [
      SystemMessage(content=load_md_file(md_path)),
      HumanMessage(content=state.court_resolutions.cuerpo),
    ]
    st_llm: Runnable = select_llm("gmn25flash").with_structured_output(DespachoJudicialBase)

    output = st_llm.invoke(prompt)

    if not isinstance(output, DespachoJudicialBase):
      return Command(
        goto="update_parent_state",
        update={
          "errors": (
            GraphErrors(
              node="review_court_resolutions_extraction",
              error_msg="❌ TypeError: LLM output is not an instance of `DespachoJudicialBase`",
            ),
          )
        },
      )

    return {"court_resolutions": output}

  except Exception as e:
    return Command(
      goto="update_parent_state",
      update={
        "errors": (
          GraphErrors(
            node="review_court_resolutions_extraction",
            error_msg=f"❌ Exception: {e}",
          ),
        )
      },
    )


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
  graph.add_node(review_court_resolutions_extraction)
  graph.add_node(classify_resolution_nature)
  graph.add_node(update_parent_state)

  # Edges
  graph.add_edge(START, "parse_ruling")
  graph.add_edge("parse_ruling", "extract_court_resolutions")
  graph.add_edge("extract_court_resolutions", "review_court_resolutions_extraction")
  graph.add_edge("review_court_resolutions_extraction", "classify_resolution_nature")
  graph.add_edge("classify_resolution_nature", "update_parent_state")
  graph.add_edge("update_parent_state", END)

  # Compile
  return graph.compile(checkpointer=checkpointer)
