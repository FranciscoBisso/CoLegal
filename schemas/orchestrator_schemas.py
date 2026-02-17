"""Data models and state definitions for the notification management system.

This module contains the Pydantic models used for state management in LangGraph,
data transfer between nodes (payloads), and the representation of judicial
notifications and resolutions. It also includes state reducer functions.
"""

from schemas.handler_schemas import NotificacionState
from schemas.loader_schemas import PDFLoaderState
from utils import DocStatus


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
class GraphState(PDFLoaderState, NotificacionState):
  """Represents the unified state of the orchestrator workflow.

  This class centralizes the state required to coordinate PDF parsing and subsequent
  notification management. By inheriting from both `PDFLoaderState` and
  `NotificacionState`, it enables the orchestrator graph to maintain full
  traceability of documents, from initial loading to final legal classification.

  Attributes:
          classified_resolutions (list[NotificacionClasificada]): List of notifications whose
                  resolutions have been classified according to their legal category.
          dir_path (Path | str): The directory path containing the PDF files to be processed.
          extracted_resolutions (list[NotificacionExtraida]): List of notifications with their
                  respective judicial resolutions extracted.
          parsed_docs (list[DocStatus]): Accumulator for documents that have been successfully
                  transformed into text/markdown.
          unparsed_docs (list[DocStatus]): List of documents that failed the parsing process
                   or integrity validation.
  """
