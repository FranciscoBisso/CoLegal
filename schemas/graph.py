"""Master state definitions for the notification management system.

This module contains the Pydantic models used for state management in LangGraph, data transfer between nodes (payloads), and the representation of judicial notifications and resolutions.
It also includes state reducer functions.
"""

from pathlib import Path
from typing import Annotated

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from schemas.doc2rulings import DespachoJudicialProcesado
from schemas.shared import GraphError, merge_lists, merge_tuples


# STATES
class GraphState(BaseModel):
  """Definition of the master state for the notification system graph.

  This schema orchestrates the top-level data flow, acting as the central hub for processed documents and error collections across all parallel threads.

  Attributes:
    court_orders (list[DespachoJudicialProcesado] | None): List of fully processed judicial resolutions (`DespachoJudicialProcesado`), managed via `merge_lists` reducer.
    dir_path (Path | str): The filesystem path to the directory containing source PDF files.
    errors (tuple[GraphError, ...] | None): A collection of `GraphError` objects, managed via `merge_tuples` reducer.
    loaded_docs (list[Document] | None): List of documents successfully converted to langchain `Document` objects, managed via `merge_lists` reducer.
    unloaded_docs (list[Document] | None): List of documents that failed the conversion/validation step to langchain `Document` objects, managed via `merge_lists` reducer.
  """

  court_orders: Annotated[list[DespachoJudicialProcesado] | None, merge_lists] = Field(
    default=None,
    description="List of fully processed judicial resolutions (despachos judiciales).",
  )
  dir_path: Path | str = Field(
    description="The filesystem path to the directory containing source PDF files."
  )
  errors: Annotated[tuple[GraphError, ...] | None, merge_tuples] = Field(
    default=None, description="The collection of errors encountered during graph execution."
  )
  loaded_docs: Annotated[list[Document] | None, merge_lists] = Field(
    default=None, description="List of documents that were loaded successfully."
  )
  unloaded_docs: Annotated[list[Document] | None, merge_lists] = Field(
    default=None, description="List of documents that were not loaded."
  )
