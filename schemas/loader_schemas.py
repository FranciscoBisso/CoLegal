"""Data models and state definitions for the PDF loader sub-graph.

This module contains the Pydantic models used for state management in
the PDF loader sub-graph, data transfer between nodes (payloads),
and the representation of the state of the PDF loader sub-graph.
"""

import operator
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field

from utils import DocStatus, FileMetadata


# REDUCERS
def reduce_unparsed_docs(existing: list[DocStatus], new_docs: list[DocStatus]) -> list[DocStatus]:
  """Reduces the list of unparsed documents based on new processing results.

  Updates the collection of unparsed documents by removing those that have
  been successfully parsed in the latest step and adding/updating those
  that failed parsing.

  Args:
          existing: The current list of unparsed documents.
          new_docs: A list of `DocStatus` objects resulting from a processing step.

  Returns:
          A new list of `DocStatus` objects representing the updated state of
          unparsed documents.
  """
  existing_map: dict[str, DocStatus] = {doc.metadata["path"]: doc for doc in existing}
  for doc in new_docs:
    if doc.is_parsed:
      existing_map.pop(doc.metadata["path"], None)
    else:
      existing_map[doc.metadata["path"]] = doc
  return list(existing_map.values())


# STATES
class PDFLoaderState(BaseModel):
  """Represents the state of the PDF loading and parsing graph.

  Attributes:
          dir_path (Path | str): The directory path where PDF files are located.
          parsed_docs (Annotated[list[DocStatus], operator.add]): A list of documents that have been successfully parsed.
          unparsed_docs (Annotated[list[DocStatus], reduce_unparsed_docs]): A list of documents that have not yet been successfully parsed.
  """

  dir_path: Path | str = Field(description="The path to the directory containing the PDF files.")
  parsed_docs: Annotated[list[DocStatus], operator.add] = Field(
    default=[], description="The list of documents that were parsed successfully."
  )
  unparsed_docs: Annotated[list[DocStatus], reduce_unparsed_docs] = Field(
    default=[], description="The list of documents that were not parsed."
  )


class SendPdf2Parse(BaseModel):
  """Represents the payload sent to parsing nodes.

  Attributes:
          pdf2parse (FileMetadata | DocStatus): The file metadata or document status object to be processed.
  """

  pdf2parse: FileMetadata | DocStatus = Field(description="The document to parse.")
