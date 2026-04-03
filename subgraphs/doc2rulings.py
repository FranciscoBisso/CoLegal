"""Subgraph for parsing court extracted_rulings.

This module contains the logic for processing individual court documents,
extracting relevant legal resolutions, and classifying their nature.
"""

from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer, Command
from rich.markdown import Markdown

from schemas.doc2rulings import (
  DespachoJudicialBase,
  DespachoJudicialProcesado,
  Doc2RulingsState,
  ResolucionesJudicialesExtraidas,
)
from schemas.shared import GraphError
from utils.helpers import CWD, load_md_file, select_llm
from utils.rich import rprint

prompts: Path = CWD / "prompts"
EXTRACT_COURT_RESOLUTIONS: str = load_md_file(prompts / "extract_court_resolution.md")

load_dotenv()
parser = select_llm("llama33")
extractor = select_llm("gpt20")


def parse_ruling(
  state: Doc2RulingsState,
) -> Command | dict[Literal["parsed_document"], DespachoJudicialBase]:
  """Parses a court document to extract its metadata and body content.

  Uses a structured LLM to map the raw text into a `DespachoJudicialBase` instance.
  If parsing fails, it redirects to the `update_parent_state` node with an error.

  Args:
    state: The current subgraph state containing the raw document text.

  Returns:
    A dictionary updating `parsed_document` or a `Command` to skip to errors.
  """

  if not state.document:
    return Command(
      goto="update_parent_state",
      update={
        "errors": (
          GraphError(
            node="parse_ruling",
            error_msg="❌ AttributeError: `state.document` not found.",
          ),
        )
      },
    )

  try:
    rprint(f"[bold orange1]⚙️  Parsing:[/] [bold grey82]{state.document.metadata['title']}[/]")

    st_llm: Runnable = parser.with_structured_output(DespachoJudicialBase)
    st_output = st_llm.invoke(state.document.page_content)

    if isinstance(st_output, DespachoJudicialBase):
      return {"parsed_document": st_output}

    return Command(
      goto="update_parent_state",
      update={
        "errors": (
          GraphError(
            node="parse_ruling",
            error_msg=f"❌ TypeError: LLM output is {type(st_output)}, not `DespachoJudicialBase`",
          ),
        )
      },
    )

  except Exception as e:
    return Command(
      goto="update_parent_state",
      update={"errors": (GraphError(node="parse_ruling", error_msg=f"❌ Exception: {e}"),)},
    )


def extract_court_resolutions(
  state: Doc2RulingsState,
) -> Command | dict[Literal["extracted_rulings"], ResolucionesJudicialesExtraidas]:
  """Identifies and extracts individual resolutions from the parsed document body.

  Uses a specialized prompt and a structured LLM to isolate specific judicial decisions within the text.
  If the prerequisite `parsed_document` is missing or extraction fails, it redirects to the `update_parent_state` node.

  Args:
    state: The current subgraph state containing the parsed document metadata and body.

  Returns:
    A dictionary updating `extracted_rulings` or a `Command` to handle errors.
  """

  if not state.parsed_document:
    return Command(
      goto="update_parent_state",
      update={
        "errors": (
          GraphError(
            node="extract_court_resolutions",
            error_msg="❌ AttributeError: `state.parsed_document` not found.",
          ),
        )
      },
    )

  try:
    rprint(f"[bold sea_green1]✂️  Extracting:[/] [bold grey82]{state.document.metadata['title']}[/]")
    prompt: list[AnyMessage] = [
      SystemMessage(
        EXTRACT_COURT_RESOLUTIONS.format(output_schema="ResolucionesJudicialesExtraidas")
      ),
      HumanMessage(f"\n\n---\n\n{state.parsed_document.textual}\n\n---"),
    ]

    st_llm: Runnable = extractor.with_structured_output(ResolucionesJudicialesExtraidas)
    st_output = st_llm.invoke(prompt)

    if isinstance(st_output, ResolucionesJudicialesExtraidas):
      return {"extracted_rulings": st_output.listado}

    return Command(
      goto="update_parent_state",
      update={
        "errors": (
          GraphError(
            node="extract_court_resolutions",
            error_msg=f"❌ TypeError: LLM output is {type(st_output)}, not `ResolucionesJudicialesExtraidas`",
          ),
        )
      },
    )

  except Exception as e:
    return Command(
      goto="update_parent_state",
      update={
        "errors": (
          GraphError(
            node="extract_court_resolutions",
            error_msg=f"❌ Exception: {e}",
          ),
        )
      },
    )


def review_court_resolutions_extraction(
  state: Doc2RulingsState,
) -> dict[Literal["extracted_rulings"], DespachoJudicialBase] | Command:
  """Reviews and refines the LLM-extracted court resolutions for quality.

  Provides a double-check mechanism to ensure that the isolated resolutions are complete and correctly formatted according to legal standards.

  Args:
    state: The current subgraph state containing the `extracted_rulings` list.

  Returns:
    A dictionary updating `extracted_rulings` or a `Command` to handle errors.
  """
  if not state.extracted_rulings:
    return Command(
      goto="update_parent_state",
      update={
        "errors": (
          GraphError(
            node="review_court_resolutions_extraction",
            error_msg="❌ AttributeError: `state.extracted_rulings` not found.",
          ),
        )
      },
    )

  try:
    md_path: Path = prompts / "review_extraction.md"
    prompt: list[AnyMessage] = [
      SystemMessage(content=load_md_file(md_path)),
      HumanMessage(content="\n\n".join(state.extracted_rulings)),
    ]
    st_llm: Runnable = select_llm("gmn25flash").with_structured_output(
      ResolucionesJudicialesExtraidas
    )
    output = st_llm.invoke(prompt)

    if isinstance(output, ResolucionesJudicialesExtraidas):
      return {"extracted_rulings": output.listado}

    return Command(
      goto="update_parent_state",
      update={
        "errors": (
          GraphError(
            node="review_court_resolutions_extraction",
            error_msg=f"❌ TypeError: LLM output is {type(output)}, not `ResolucionesJudicialesExtraidas`",
          ),
        )
      },
    )

  except Exception as e:
    return Command(
      goto="update_parent_state",
      update={
        "errors": (
          GraphError(
            node="review_court_resolutions_extraction",
            error_msg=f"❌ Exception: {e}",
          ),
        )
      },
    )


def classify_resolution_nature(state: Doc2RulingsState):
  """Analyzes and categorizes the legal nature of each extracted resolution.

  Determines if a resolution is procedural, substantive, or administrative,
  adding an extra layer of semantic classification for the RAG system.

  Args:
    state: The current subgraph state containing the processed resolutions.
  """
  pass


def update_parent_state(
  state: Doc2RulingsState,
) -> dict[Literal["court_orders", "errors"], list[DespachoJudicialProcesado] | tuple[GraphError]]:
  """Propagates the processed ruling results back to the parent graph.

  Consolidates the parsed metadata and the extracted resolutions into a `DespachoJudicialProcesado` object.
  Then, updates the parent's `court_orders` list.
  Finally, it handles the fanned-in propagation of errors if they occurred.

  Args:
    state: The final state of the document processing subgraph.

  Returns:
    Command: A LangGraph `Command` to update the parent state and end the subgraph.
  """

  previous_errors: tuple[GraphError, ...] = state.errors or ()
  if not state.parsed_document:
    return Command(
      graph=Command.PARENT,
      update={
        "errors": previous_errors
        + (
          GraphError(
            node="update_parent_state",
            error_msg="❌ AttributeError: `state.parsed_document` not found.",
          ),
        )
      },
    )

  if not state.extracted_rulings:
    return Command(
      graph=Command.PARENT,
      update={
        "errors": previous_errors
        + (
          GraphError(
            node="update_parent_state",
            error_msg="❌ AttributeError: `state.extracted_rulings` not found.",
          ),
        )
      },
    )

  final_result: DespachoJudicialProcesado = DespachoJudicialProcesado(
    metadatos=state.document.metadata,
    **state.parsed_document.model_dump(),
    resoluciones_extraidas=state.extracted_rulings,
  )

  return Command(
    graph=Command.PARENT,
    update={"court_orders": [final_result], "errors": state.errors},
  )


def build_doc2ruling_parser(checkpointer: Checkpointer = None) -> CompiledStateGraph:
  """Constructs and compiles the `StateGraph` for court ruling parsing.

  Args:
    checkpointer: Optional persistence layer for the graph state. Defaults to `None`.

  Returns:
    The compiled subgraph instance (`CompiledStateGraph`) ready for execution.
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
  # graph.add_edge("extract_court_resolutions", "review_court_resolutions_extraction")
  # graph.add_edge("review_court_resolutions_extraction", "classify_resolution_nature")
  # graph.add_edge("classify_resolution_nature", "update_parent_state")
  # graph.add_edge("update_parent_state", END)
  graph.add_edge("extract_court_resolutions", "update_parent_state")
  graph.add_edge("update_parent_state", END)

  # Compile
  return graph.compile(checkpointer=checkpointer)


if __name__ == "__main__":
  rprint(Markdown(EXTRACT_COURT_RESOLUTIONS))
