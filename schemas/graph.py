"""Data models and state definitions for the notification management system.

This module contains the Pydantic models used for state management in LangGraph,
data transfer between nodes (payloads), and the representation of judicial
notifications and resolutions. It also includes state reducer functions.
"""

from pathlib import Path
from typing import Annotated

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from schemas.doc2rulings import DespachoJudicialBase


# SCHEMAS
class FileMetadata(BaseModel):
  """Represents metadata for a file.

  Attributes:
    name (str): The name of the file.
    path (pathlib.Path): The absolute path to the file.
  """

  name: str = Field(description="The name of the file.")
  path: Path = Field(description="The complete path to the file.")


# REDUCERS
def merge_lists(existing: list | None, new: list | None) -> list:
  """Reduces the existing list by merging it with a new list.

  Filters out None values to ensure the state remains a clean list.

  Args:
    existing: The current list in the state.
    new: New document(s) to add, or None.

  Returns:
    A new list containing all non-None documents.
  """
  if existing is None:
    existing = []

  if new is None:
    return existing

  new_list = new if isinstance(new, list) else [new]

  # Filter None values from the new batch
  cleaned_new = [item for item in new_list if item is not None]

  return existing + cleaned_new


# STATES
class GraphState(BaseModel):
  """Represents the overall state of the graph.

  Attributes:
    dir_path (pathlib.Path | str): The directory path containing the PDF files to be processed.
    loaded_docs (Annotated[list[Document], operator.add]): List of documents that have been successfully loaded (transformed into text/markdown).
    unloaded_docs (Annotated[list[Document], operator.add]): List of documents that have not been successfully loaded (transformed into text/markdown).
  """

  dir_path: Path | str = Field(description="The path to the directory containing the PDF files.")
  loaded_docs: Annotated[list[Document], merge_lists] = Field(
    default_factory=list, description="The list of documents that were loaded successfully."
  )
  unloaded_docs: Annotated[list[Document], merge_lists] = Field(
    default_factory=list, description="The list of documents that were not loaded."
  )
  court_rulings: Annotated[list[DespachoJudicialBase], merge_lists] = Field(
    default_factory=list, description="The list of court processed rulings."
  )
