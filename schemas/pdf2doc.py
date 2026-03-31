"""State definitions for the PDF loader workflow."""

from enum import Enum
from typing import Annotated

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from schemas.shared import GraphError, merge_tuples
from utils.helpers import FileMetadata


# ENUMS
class ConversionStatus(str, Enum):
  PENDING = "pending"
  SUCCESS = "success"


# STATES
class PDF2DocState(BaseModel):
  """Represents the state for subgraph.

  This subgraph is responsible for loading PDF files and converting them into langchain `Document` objects.

  Attributes:
    document (Document | None): The loaded document.
    errors (Annotated[tuple[GraphError], merge_tuples]): The collection of errors encountered during graph execution.
    file_metadata (FileMetadata): The file's metadata: name and path.
    status (ConversionStatus): The conversion's status: PENDING or SUCCESS.
  """

  document: Document | None = Field(default=None, description="The loaded document.")
  errors: Annotated[tuple[GraphError, ...] | None, merge_tuples] = Field(
    default=None, description="The collection of errors encountered during graph execution."
  )
  file_metadata: FileMetadata = Field(description="The file's metadata.")
  status: ConversionStatus = Field(
    default=ConversionStatus.PENDING, description="The conversion's status: PENDING or SUCCESS."
  )
