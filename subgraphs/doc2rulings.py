"""Subgraph for parsing court extracted_rulings.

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


def parse_ruling(
  state: Doc2RulingsState,
) -> Command | dict[Literal["parsed_document"], DespachoJudicialBase]:
  """Parses the court ruling to extract metadata and body content.

  Args:
    `state`: Current subgraph state containing the document text.

  Returns:
    Updates state's key: `parsed_document` with the parsed document; or `errors` and redirects to node `update_parent_state`.
  """

  rprint(f"[bold orange1]📄 Parsing:[/] [bold grey82]{state.document.metadata['title']}[/]")

  try:
    st_llm: Runnable = select_llm("gmn25flash").with_structured_output(DespachoJudicialBase)
    st_output = st_llm.invoke(state.document.page_content)

    if not isinstance(st_output, DespachoJudicialBase):
      return Command(
        goto="update_parent_state",
        update={
          "errors": (
            GraphError(
              node="parse_ruling",
              error_msg="❌ TypeError: LLM output is not an instance of `DespachoJudicialBase`",
            ),
          )
        },
      )

    return {"parsed_document": st_output}

  except Exception as e:
    return Command(
      goto="update_parent_state",
      update={"errors": (GraphError(node="parse_ruling", error_msg=f"❌ Exception: {e}"),)},
    )


def extract_court_resolutions(
  state: Doc2RulingsState,
) -> Command | dict[Literal["extracted_rulings"], ResolucionesJudicialesExtraidas]:
  """Identifies and extracts individual resolutions from the ruling text.

  Args:
    state: Current subgraph state.
  """

  rprint(f"[bold sea_green1]📄 Extracting:[/] [bold grey82]{state.document.metadata['title']}[/]")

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
    prompt: list[AnyMessage] = [
      SystemMessage(
        EXTRACT_COURT_RESOLUTIONS.format(output_schema="ResolucionesJudicialesExtraidas")
      ),
      HumanMessage(f"\n\n---\n\n{state.parsed_document.cuerpo}\n\n---"),
    ]

    st_llm: Runnable = select_llm("gmn25flash").with_structured_output(
      ResolucionesJudicialesExtraidas
    )
    st_output = st_llm.invoke(prompt)

    if not isinstance(st_output, ResolucionesJudicialesExtraidas):
      return Command(
        goto="update_parent_state",
        update={
          "errors": (
            GraphError(
              node="extract_court_resolutions",
              error_msg="❌ TypeError: LLM output is not an instance of `ResolucionesJudicialesExtraidas`",
            ),
          )
        },
      )

    return {"extracted_rulings": st_output.listado}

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


def review_court_resolutions_extraction(state: Doc2RulingsState):
  """Reviews the extracted court resolutions and updates them if needed.

  Args:
    state: Current subgraph state.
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

    if not isinstance(output, DespachoJudicialBase):
      return Command(
        goto="update_parent_state",
        update={
          "errors": (
            GraphError(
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
          GraphError(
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


def update_parent_state(
  state: Doc2RulingsState,
) -> dict[Literal["court_orders", "errors"], list[DespachoJudicialProcesado] | tuple[GraphError]]:
  """Updates the parent graph state with the parsed ruling results.

  Ensures the fan-out/fan-in in the main graph works correctly by updating the common lists.

  Args:
    state: Current subgraph state with processed findings.

  Returns:
    Command: A `Command` object to update the parent state.
  """

  if not state.extracted_rulings:
    return Command(
      graph=Command.PARENT,
      update={
        "errors": (
          GraphError(
            node="update_parent_state",
            error_msg="❌ AttributeError: `state.extracted_rulings` not found.",
          ),
        )
      },
    )
  if not state.parsed_document:
    return Command(
      graph=Command.PARENT,
      update={
        "errors": (
          GraphError(
            node="update_parent_state",
            error_msg="❌ AttributeError: `state.parsed_document` not found.",
          ),
        )
      },
    )

  final_result: DespachoJudicialProcesado = DespachoJudicialProcesado(
    **state.parsed_document.model_dump(),
    resoluciones_extraidas=state.extracted_rulings,
  )

  return Command(graph=Command.PARENT, update={"court_orders": [final_result]})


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
