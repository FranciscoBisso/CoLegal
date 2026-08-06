"""Subgraph for parsing court extracted_rulings.

This module contains the logic for processing individual court documents, extracting relevant legal resolutions, and classifying their nature.
"""

from pathlib import Path
from typing import Any, Literal

from langchain_core.exceptions import LangChainException, OutputParserException
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer, Command, N, Send, StreamWriter
from pydantic import ValidationError

from schemas.doc2rulings import (
  DespachoJudicialBase,
  DespachoJudicialProcesado,
  Doc2RulingsState,
  ResolucionClasificada,
  ResolucionesExtraidas,
  SilogismoJuridico,
)
from schemas.shared import GraphError, merge_tuples
from utils.helpers import CWD, dispatch_error, load_md_file, select_llm
from utils.rich_utils import rprint

prompts: Path = CWD / "prompts"
CLASSIFY: str = load_md_file(prompts / "classify_court_resolution.md")
EXTRACT: str = load_md_file(prompts / "extract_court_resolution.md")


classifier = select_llm("llama33")
extractor = select_llm("gmn25lite")
parser = select_llm("gpt120")


def parse_ruling(state: Doc2RulingsState, config: RunnableConfig, writer: StreamWriter) -> Command[N] | dict[Literal["parsed_document"], DespachoJudicialBase]:
  """Parses a court document to extract its metadata and body content.

  Uses a structured LLM to map the raw text into a `DespachoJudicialBase` instance.
  If parsing fails, it redirects to the `update_parent_state` node with an error.

  Args:
    state: The current subgraph state containing the raw document text.
    config: The configuration for the runnable.
    writer: The writer for the runnable.

  Returns:
    A dictionary updating `parsed_document` or a `Command` to skip to errors.
  """
  if not state.document:
    return dispatch_error(
      config=config,
      error=AttributeError("`state.document` not found"),
      goto="update_parent_state",
    )

  try:
    rprint(f"[bold orange1]⚙️  Parsing:[/] [bold grey82]{state.document.metadata.get('title', 'untitled')}[/]")

    writer({"action": f"Analizando la estructura del escrito: {state.document.metadata.get('title', 'untitled')}"})

    st_llm: Runnable[Any, Any] = parser.with_structured_output(DespachoJudicialBase)
    st_output = st_llm.invoke(state.document.page_content)

    if isinstance(st_output, DespachoJudicialBase):
      return {"parsed_document": st_output}

    return dispatch_error(
      config=config,
      error=TypeError(f"LLM output is {type(st_output)}, not `DespachoJudicialBase`"),
      goto="update_parent_state",
    )

  except (OutputParserException, ValidationError, LangChainException) as e:
    return dispatch_error(config=config, error=e, goto="update_parent_state")


def extract_court_rulings(state: Doc2RulingsState, config: RunnableConfig, writer: StreamWriter) -> Command[N] | dict[Literal["extracted_rulings"], list[SilogismoJuridico]]:
  """Identifies and extracts individual resolutions from the parsed document body.

  Uses a specialized prompt and a structured LLM to isolate specific judicial decisions within the text,
  following a syllogistic structure (plataforma_juridica, plataforma_factica, conclusion).
  If the prerequisite `parsed_document` is missing or extraction fails, it redirects to the `update_parent_state` node.

  Args:
    state: The current subgraph state containing the parsed document metadata and body.
    config: The configuration for the runnable.
    writer: The writer for the runnable.

  Returns:
    A dictionary updating `extracted_rulings` or a `Command` to handle errors.
  """
  if not state.parsed_document:
    return dispatch_error(
      config=config,
      error=AttributeError("`state.parsed_document` not found"),
      goto="update_parent_state",
    )

  try:
    rprint(f"[bold sea_green1]✂️  Extracting:[/] [bold grey82]{state.document.metadata.get('title', 'untitled')}[/]")

    writer({"action": f"Identificando resoluciones de {state.document.metadata.get('title', 'untitled')}"})

    prompt: list[AnyMessage] = [
      SystemMessage(EXTRACT.format(output_schema="ResolucionesExtraidas")),
      HumanMessage(f"\n\n---\n\n{state.parsed_document.textual}\n\n---"),
    ]

    st_llm: Runnable[Any, Any] = extractor.with_structured_output(ResolucionesExtraidas)
    st_output = st_llm.invoke(prompt)

    if not isinstance(st_output, ResolucionesExtraidas):
      return dispatch_error(
        config=config,
        error=TypeError(f"LLM output is {type(st_output)}, not `ResolucionesExtraidas`"),
        goto="update_parent_state",
      )

    if not st_output.listado:
      return dispatch_error(
        config=config,
        error=ValueError(f"LLM output is {type(st_output)}, but field `listado` is empty."),
        goto="update_parent_state",
      )

    if not all(isinstance(item, SilogismoJuridico) for item in st_output.listado):
      return dispatch_error(
        config=config,
        error=ValueError(f"LLM output is {type(st_output)}, but field `listado` contains invalid items."),
        goto="update_parent_state",
      )

    return {"extracted_rulings": st_output.listado}  # noqa: TRY300

  except (OutputParserException, ValidationError, LangChainException) as e:
    return dispatch_error(config=config, error=e, goto="update_parent_state")


def map2classification(state: Doc2RulingsState, writer: StreamWriter) -> Literal["update_parent_state"] | list[Send]:
  """Triggers parallel classification of extracted court rulings.

  Args:
    state: The current subgraph state containing the extracted rulings.
    writer: The writer for the runnable.

  Returns:
    A list of `Send` objects targeting the `classify_court_ruling` node, or `update_parent_state` if no valid rulings were extracted.
  """
  if not state.extracted_rulings:
    return "update_parent_state"

  if not all(isinstance(r, SilogismoJuridico) for r in state.extracted_rulings):
    return "update_parent_state"

  writer({"action": f"Clasificando resoluciones ({len(state.extracted_rulings)}) de {state.document.metadata.get('title', 'untitled')}"})
  return [Send(node="classify_court_ruling", arg=ruling) for ruling in state.extracted_rulings]


def classify_court_ruling(state: SilogismoJuridico, config: RunnableConfig, writer: StreamWriter) -> Command[N] | dict[Literal["classified_rulings"], list[ResolucionClasificada]]:
  """Analyzes and categorizes the legal nature of an extracted court ruling.

  Args:
    state: a `SilogismoJuridico` instance.
    config: The configuration for the runnable.
    writer: The writer for the runnable.

  Returns:
    A dictionary updating `classified_rulings` or a `Command` to handle errors.
  """
  try:
    rprint("[bold medium_purple1]🏷️  Classifying rulings...[/]")
    writer({"action": "Classifying rulings..."})

    prompt: list[AnyMessage] = [
      SystemMessage(CLASSIFY.format(output_schema="ResolucionClasificada")),
      HumanMessage(f"\n\n---\n\n```python\n{state}\n```\n\n---"),
    ]
    st_llm: Runnable[Any, Any] = classifier.with_structured_output(ResolucionClasificada)
    st_output = st_llm.invoke(prompt)

    if isinstance(st_output, ResolucionClasificada):
      return {"classified_rulings": [st_output]}

    return dispatch_error(
      config=config,
      error=TypeError(f"LLM output is {type(st_output)}, not `ResolucionClasificada`"),
      goto="update_parent_state",
    )
  except (OutputParserException, ValidationError, LangChainException) as e:
    return dispatch_error(config=config, error=e, goto="update_parent_state")


def update_parent_state(state: Doc2RulingsState, config: RunnableConfig) -> Command[N]:
  """Propagates the processed ruling results back to the parent graph.

  Consolidates the parsed metadata and the extracted resolutions into a `DespachoJudicialProcesado` object.
  Then, updates the parent's `court_orders` list.
  Finally, it handles the fanned-in propagation of errors if they occurred.

  Args:
    state: The final state of the document processing subgraph.
    config: The configuration for the runnable.

  Returns:
    Command: A LangGraph `Command` to update the parent state and end the subgraph.
  """
  previous_errors: tuple[GraphError, ...] = state.errors or ()
  if not state.parsed_document:
    error: tuple[GraphError] = (
      GraphError(
        node=config["metadata"].get("langgraph_node", "unknown"),
        error_msg="`state.parsed_document` not found.",
        exception_type="AttributeError",
        thread_id=config["metadata"].get("thread_id", "unknown"),
      ),
    )
    return Command(graph=Command.PARENT, update={"errors": merge_tuples(existing=previous_errors, new=error)})

  if not state.classified_rulings:
    error: tuple[GraphError] = (
      GraphError(
        node=config["metadata"].get("langgraph_node", "unknown"),
        error_msg="`state.classified_rulings` not found.",
        exception_type="AttributeError",
        thread_id=config["metadata"].get("thread_id", "unknown"),
      ),
    )
    return Command(graph=Command.PARENT, update={"errors": merge_tuples(existing=previous_errors, new=error)})

  final_result: DespachoJudicialProcesado = DespachoJudicialProcesado(
    metadatos=state.document.metadata,
    **state.parsed_document.model_dump(),
    resoluciones=state.classified_rulings,
  )

  return Command(
    graph=Command.PARENT,
    update={"court_orders": [final_result], "errors": state.errors},
  )


def build_doc2ruling_parser(checkpointer: Checkpointer = None) -> CompiledStateGraph[Doc2RulingsState]:
  """Constructs and compiles the `StateGraph` for court ruling parsing.

  Args:
    checkpointer: Optional persistence layer for the graph state. Defaults to `None`.

  Returns:
    The compiled subgraph instance (`CompiledStateGraph`) ready for execution.
  """
  graph: StateGraph[Doc2RulingsState] = StateGraph(Doc2RulingsState)

  # Nodes
  graph.add_node(parse_ruling)
  graph.add_node(extract_court_rulings)
  graph.add_node(map2classification)
  graph.add_node(classify_court_ruling)
  graph.add_node(update_parent_state, defer=True)

  # Edges
  graph.add_edge(START, "parse_ruling")
  graph.add_edge("parse_ruling", "extract_court_rulings")
  graph.add_conditional_edges(
    source="extract_court_rulings",
    path=map2classification,
    path_map=["classify_court_ruling", "update_parent_state"],
  )
  graph.add_edge("classify_court_ruling", "update_parent_state")
  graph.add_edge("update_parent_state", END)

  # Compile
  return graph.compile(checkpointer=checkpointer)


if __name__ == "__main__":
  from rich.markdown import Markdown

  rprint("[bold sea_green1]EXTRACT:[/]", Markdown(EXTRACT))
  rprint(f"\n\n[bold cyan]{'===' * 15}[/]\n\n")
  rprint("[bold medium_purple1]CLASSIFY:[/]", Markdown(CLASSIFY))
