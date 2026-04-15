"""Schema definitions for the PDF-to-Document conversion workflow.

Contains the Pydantic models and Enums that define the state and status of the PDF loading subgraph.
"""

from enum import Enum
from typing import Annotated

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from schemas.shared import GraphError, merge_tuples
from utils.helpers import FileMetadata


# ENUMS
class ConversionStatus(str, Enum):
  """Tracks the state of a document's conversion from PDF to Markdown.

  Attributes:
    PENDING: Extraction is incomplete or quality validation failed (requires OCR).
    SUCCESS: Document text was successfully extracted and validated.
  """

  PENDING = "pending"
  SUCCESS = "success"


# STATES
class PDF2DocState(BaseModel):
  """Definition of the local state for the `pdf2doc` subgraph.

  This schema manages the lifecycle of a single PDF file as it moves through the extraction and validation nodes.

  Attributes:
    document (`Document | None`): The LangChain document object containing the extracted text.
    errors (`tuple[GraphError, ...] | None`): A tuple of errors managed via the `merge_tuples` reducer.
    file_metadata (`FileMetadata`): Information about the source file (name, path).
    status (`ConversionStatus`): The current conversion status: PENDING or SUCCESS.
  """

  document: Document | None = Field(default=None, description="The loaded document.")
  errors: Annotated[tuple[GraphError, ...] | None, merge_tuples] = Field(
    default=None, description="The collection of errors encountered during graph execution."
  )
  file_metadata: FileMetadata = Field(description="The file's metadata.")
  status: ConversionStatus = Field(
    default=ConversionStatus.PENDING, description="The conversion's status: PENDING or SUCCESS."
  )
