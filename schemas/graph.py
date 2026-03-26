"""Data models and state definitions for the notification management system.

This module contains the Pydantic models used for state management in LangGraph,
data transfer between nodes (payloads), and the representation of judicial
notifications and resolutions. It also includes state reducer functions.
"""

from pathlib import Path
from typing import Annotated

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from schemas.common import GraphErrors, merge_lists, merge_tuples
from schemas.doc2rulings import DespachoJudicialBase


# STATES
class GraphState(BaseModel):
  """Represents the overall state of the graph.

  Attributes:
    court_rulings (Annotated[list[DespachoJudicialBase], merge_lists]): List of court processed rulings.
    dir_path (pathlib.Path | str): The directory path containing the PDF files to be processed.
    errors (Annotated[tuple[GraphErrors], merge_tuples]): The errors encountered during graph execution.
    loaded_docs (Annotated[list[Document], merge_lists]): List of documents that have been successfully loaded (transformed into text/markdown).
    unloaded_docs (Annotated[list[Document], merge_lists]): List of documents that have not been successfully loaded (transformed into text/markdown).
  """

  court_rulings: Annotated[list[DespachoJudicialBase] | None, merge_lists] = Field(
    default=None, description="The list of court processed rulings."
  )
  errors: Annotated[tuple[GraphErrors, ...] | None, merge_tuples] = Field(
    default=None, description="The collection of errors encountered during graph execution."
  )
  dir_path: Path | str = Field(description="The path to the directory containing the PDF files.")
  loaded_docs: Annotated[list[Document] | None, merge_lists] = Field(
    default=None, description="The list of documents that were loaded successfully."
  )
  unloaded_docs: Annotated[list[Document] | None, merge_lists] = Field(
    default=None, description="The list of documents that were not loaded."
  )
