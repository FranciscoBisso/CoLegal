"""Common schemas and state's reducers shared across multiple graphs."""

from pathlib import Path
from typing import Any, NamedTuple

from pydantic import BaseModel, Field


# SCHEMAS
class FileMetadata(BaseModel):
  """Technical metadata representing a file in the local filesystem.

  Attributes:
    name (`str`): The name of the file.
    path (`pathlib.Path`): The absolute path to the file.
  """

  name: str = Field(description="The name of the file.")
  path: Path = Field(description="The absolute path to the file.")


class GraphError(NamedTuple):
  """Standardized error structure for graph and node failures.

  Attributes:
    thread_id (`str`): The thread ID of the graph.
    node (`str`): The name of the node where the failure was caught.
    error_msg (`str`): A descriptive message or traceback of the error.
    exception_type (`str`): The Python exception class name (e.g., 'ValueError').
    traceback (`str | None`): The full traceback if captured.
  """

  thread_id: str
  node: str
  error_msg: str
  exception_type: str = "UnknownError"
  traceback: str | None = None


# REDUCERS
def merge_lists(existing: list[Any] | None, new: list[Any] | None) -> list[Any]:
  """State reducer that merges two lists, filtering out `None` values.

  Ensures that the graph state remains clean by consolidating parallel updates
  into a single contiguous list.

  Args:
    existing (`list | None`): The current list in the graph state.
    new (`list | None`): The new data (list or single item) to be merged.

  Returns:
    A new list containing all consolidated non-None elements.
  """
  if existing is None:
    existing = []

  if new is None:
    return existing

  new_list = new if isinstance(new, list) else [new]

  # Filter None values from the new batch
  cleaned_new = [item for item in new_list if item is not None]

  return existing + cleaned_new


def merge_tuples(existing: tuple[Any, ...] | None, new: tuple[Any, ...] | None) -> tuple[Any, ...]:
  """State reducer that merges two tuples, filtering out `None` values.

  Used primarily for error collection, ensuring that multiple node failures
  are captured in a single immutable sequence.

  Args:
    existing (`tuple | None`): The current tuple in the graph state.
    new (`tuple | None`): The new data (tuple or single item) to be merged.

  Returns:
    A new tuple containing all consolidated non-None elements.
  """
  if existing is None:
    existing = ()

  if existing and new is None:
    return existing

  new_tuple = new if isinstance(new, tuple) else (new,)

  cleaned_new = tuple(item for item in new_tuple if item is not None)

  return existing + cleaned_new
