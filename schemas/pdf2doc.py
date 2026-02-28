"""State definitions for the PDF loader workflow."""

from enum import Enum

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from schemas.graph import FileMetadata


# ENUMS
class ConversionStatus(str, Enum):
  PENDING = "pending"
  SUCCESS = "success"


# STATES
class PDF2DocState(BaseModel):
  """Represents the state for subgraph.

  Attributes:
    document (Document | None): The loaded document.
    file_metadata (FileMetadata): The file's metadata: name and path.
    status (ConversionStatus): The conversion's status: PENDING or SUCCESS.
  """

  document: Document | None = Field(default=None, description="The loaded document.")
  file_metadata: FileMetadata = Field(description="The file's metadata.")
  status: ConversionStatus = Field(
    default=ConversionStatus.PENDING, description="The conversion's status: PENDING or SUCCESS."
  )
