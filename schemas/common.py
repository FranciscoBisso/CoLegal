"""Common schemas used by graphs' states."""

from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel, Field


# SCHEMAS
class FileMetadata(BaseModel):
  """Represents metadata for a file.

  Attributes:
    name (str): The name of the file.
    path (pathlib.Path): The absolute path to the file.
  """

  name: str = Field(description="The name of the file.")
  path: Path = Field(description="The complete path to the file.")


class GraphErrors(NamedTuple):
  """Represents the errors encountered during graph execution.

  Attributes:
    node (str): The node where the error occurred.
    error_msg (str): The error message.
  """

  node: str
  error_msg: str


# REDUCERS
def merge_lists(existing: list | None, new: list | None) -> list:
  """Reduces the existing list by merging it with a new list.

  Filters out None values to ensure the state remains a clean list.

  Args:
    existing: The current list in the state.
    new: New document(s) to add, or None.

  Returns:
    list: A new list containing all non-None documents.
  """
  if existing is None:
    existing = []

  if new is None:
    return existing

  new_list = new if isinstance(new, list) else [new]

  # Filter None values from the new batch
  cleaned_new = [item for item in new_list if item is not None]

  return existing + cleaned_new


def merge_tuples(existing: tuple | None, new: tuple | None) -> tuple:
  """Reduces the existing tuple by merging it with a new tuple.

  Filters out None values to ensure the state remains a clean list.

  Args:
    existing: The current tuple in the state.
    new: New tuple(s) to add, or None.

  Returns:
    tuple: A new tuple containing all non-None items.
  """
  if existing is None:
    existing = tuple()

  if new is None:
    return existing

  new_tuple = new if isinstance(new, tuple) else (new,)

  cleaned_new = [item for item in new_tuple if item is not None]

  return existing + tuple(cleaned_new)
