"""Sequential PDF processing module using PyMuPDF4LLM and RapidOCR.

This module defines a LangGraph-based workflow for loading PDF documents sequentially.
It first attempts to extract text using PyMuPDF4LLM. If the extraction is deemed corrupt or insufficient, it falls back to OCR using RapidOCR.
"""

from pathlib import Path
from typing import Literal

import pymupdf.layout  # noqa: F401
from langchain_community.document_loaders.parsers.pdf import extract_from_images_with_rapidocr
from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer, Command
from pdf2image import convert_from_path
from PIL.Image import Image
from pymupdf4llm import to_markdown

from schemas.pdf2doc import ConversionStatus, PDF2DocState
from schemas.shared import GraphError
from utils.helpers import clean_text, traceback2str, validate_content
from utils.rich import rprint

VALIDATION_KEYWORDS: list[str] = ["digitally", "signed", "date"]


def load_with_pymupdf4llm(
  state: PDF2DocState, config: RunnableConfig
) -> dict[Literal["document", "errors", "status"], Document | tuple[GraphError] | ConversionStatus]:
  """Extracts document text from a PDF using `PyMuPDF4LLM`.

  Performs text extraction and validates the result using predefined keywords.
  If quality is insufficient or an exception occurs, it returns a `PENDING` status to signal for an OCR fallback.

  Args:
    state: The current state containing the file metadata.

  Returns:
    A dictionary containing:
      - `"document"`: The LangChain `Document` with extracted text.
      - `"status"`: `SUCCESS` if text is quality-validated, otherwise `PENDING`.
      - `"errors"` (optional): A tuple of `GraphError` if extraction failed.
  """

  try:
    rprint(
      f"📄 [bold blue]Processing with[/] [bold orange1]PyMuPDF4LLM[/][bold blue]:[/] [bold grey82]{state.file_metadata.name}[/]"
    )
    with pymupdf.open(str(state.file_metadata.path)) as pymu_doc:
      # Handle potential None metadata and ensure it's a mapping for unpacking
      metadata: dict[str, str | Path | None] = {
        **(pymu_doc.metadata or {}),
        "path": state.file_metadata.path,
      }

      result: str | list[dict[str, str]] | None = to_markdown(doc=pymu_doc, show_progress=True)

      match result:
        case str():
          extracted_txt: str = result
        case list():
          extracted_txt: str = "\n\n".join(
            chunk.get("text", "") if isinstance(chunk, dict) else str(chunk) for chunk in result
          )
        case _:
          extracted_txt: str = str(result)

      doc: Document = Document(metadata=metadata, page_content=extracted_txt)

      return (
        {"document": doc, "status": ConversionStatus.SUCCESS}
        if validate_content(text=extracted_txt, keywords=VALIDATION_KEYWORDS)
        else {
          "document": doc,
          "errors": (
            GraphError(
              node=config["metadata"].get("langgraph_node", "unknown"),
              error_msg=f"PyMuPDF4LLM failed to extract quality text for: `{state.file_metadata.name}`",
              exception_type="ValueError",
              thread_id=config["metadata"].get("thread_id", "unknown"),
            ),
          ),
          "status": ConversionStatus.PENDING,
        }
      )

      if validate_content(text=extracted_txt, keywords=VALIDATION_KEYWORDS):
        return {"document": doc, "status": ConversionStatus.SUCCESS}

      return {
        "document": doc,
        "errors": (
          GraphError(
            node=config["metadata"].get("langgraph_node", "unknown"),
            error_msg=f"PyMuPDF4LLM failed to extract quality text for: `{state.file_metadata.name}`",
            exception_type="ValueError",
            thread_id=config["metadata"].get("thread_id", "unknown"),
          ),
        ),
        "status": ConversionStatus.PENDING,
      }

  except Exception as e:
    return {
      "status": ConversionStatus.PENDING,
      "errors": (
        GraphError(
          node=config["metadata"].get("langgraph_node", "unknown"),
          error_msg=str(e),
          exception_type=type(e).__name__,
          traceback=traceback2str(e),
          thread_id=config["metadata"].get("thread_id", "unknown"),
        ),
      ),
    }


def continue_or_ocr(
  state: PDF2DocState, config: RunnableConfig
) -> Literal["load_with_rapidocr", "update_parent_state"]:
  """Decides whether to continue to the main graph or fallback to OCR.

  Args:
    state: The current state of the subgraph.

  Returns:
    Literal["load_with_rapidocr", "update_parent_state"]: The next node to execute
    based on the current conversion status.
  """

  return "load_with_rapidocr" if state.status != ConversionStatus.SUCCESS else "update_parent_state"


def load_with_rapidocr(
  state: PDF2DocState, config: RunnableConfig
) -> dict[Literal["document", "errors", "status"], Document | tuple[GraphError] | ConversionStatus]:
  """Extracts document text using `RapidOCR` as an image-to-text fallback.

  Converts PDF pages to images and performs OCR.
  Then, it validates the results against quality keywords.

  Args:
    state: The current state containing file metadata and previous documents.

  Returns:
    A dictionary containing:
      - `"document"`: The OCRed LangChain `Document`.
      - `"status"`: `SUCCESS` if quality-validated, otherwise `PENDING`.
      - `"errors"` (optional): A tuple of `GraphError` if OCR failed.
  """

  try:
    rprint(
      f"📄 [bold blue]Processing with[/] [bold light_coral]RapidOCR[/][bold blue]:[/] [bold grey82]{state.file_metadata.name}[/]"
    )
    file_path = str(state.file_metadata.path)
    pages2images: list[Image] = convert_from_path(file_path, fmt="png", dpi=200)

    # Perform OCR
    extraction_output: str = extract_from_images_with_rapidocr(pages2images)  # type: ignore
    extracted_txt: str = clean_text(extraction_output)

    metadata: dict = (
      state.document.metadata
      if state.document
      else {"path": file_path, "title": state.file_metadata.name}
    )
    doc = Document(metadata=metadata, page_content=extracted_txt)

    if validate_content(text=extracted_txt, keywords=VALIDATION_KEYWORDS):
      return {"document": doc, "status": ConversionStatus.SUCCESS}

    return {
      "document": doc,
      "errors": (
        GraphError(
          node=config["metadata"].get("langgraph_node", "unknown"),
          error_msg=f"RapidOCR failed to extract quality text for: `{state.file_metadata.name}`",
          exception_type="ValueError",
          thread_id=config["metadata"].get("thread_id", "unknown"),
        ),
      ),
      "status": ConversionStatus.PENDING,
    }

  except Exception as e:
    return {
      "status": ConversionStatus.PENDING,
      "errors": (
        GraphError(
          node=config["metadata"].get("langgraph_node", "unknown"),
          error_msg=str(e),
          exception_type=type(e).__name__,
          traceback=traceback2str(e),
          thread_id=config["metadata"].get("thread_id", "unknown"),
        ),
      ),
    }


def update_parent_state(state: PDF2DocState, config: RunnableConfig) -> Command:
  """Propagates the subgraph results back to the parent graph.

  Uses `Command.PARENT` to update state's keys (`loaded_docs`, `unloaded_docs`, and `errors`) ensuring correct fan-in behavior in the main graph.

  Args:
    state: The processed state of the PDF loader subgraph.

  Returns:
    Command: A LangGraph `Command` to update the parent state and end the subgraph.
  """
  doc_destination: Literal["loaded_docs", "unloaded_docs"] = (
    "loaded_docs" if state.status == ConversionStatus.SUCCESS else "unloaded_docs"
  )

  # If both extraction methods failed with exceptions, state.document might be None.
  # We rely on the parent state's reducer (add_docs) to handle this safely (e.g., by
  # filtering it out or handling it as an empty update).
  return Command(
    update={doc_destination: [state.document], "errors": state.errors}, graph=Command.PARENT
  )


def build_pdf2doc_loader(checkpointer: Checkpointer = None) -> CompiledStateGraph:
  """Constructs and compiles the `StateGraph` for sequential PDF processing.

  Args:
    checkpointer: Optional persistence for the subgraph state. Defaults to `None`.

  Returns:
    The compiled subgraph instance (`CompiledStateGraph`) ready for execution.
  """
  graph: StateGraph[PDF2DocState] = StateGraph(PDF2DocState)

  # Nodes
  graph.add_node(load_with_pymupdf4llm)
  graph.add_node(load_with_rapidocr)
  graph.add_node(update_parent_state)

  # Edges
  graph.add_edge(START, "load_with_pymupdf4llm")
  graph.add_conditional_edges(
    source="load_with_pymupdf4llm",
    path=continue_or_ocr,
    path_map=["load_with_rapidocr", "update_parent_state"],
  )
  graph.add_edge("load_with_rapidocr", "update_parent_state")
  graph.add_edge("update_parent_state", END)

  # Compile
  return graph.compile(checkpointer=checkpointer)
