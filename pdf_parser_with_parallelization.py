"""
Loads pdf using PyMuPDF4LLM + RapidOCR
"""

from operator import add
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

import pymupdf.layout  # noqa: F401
import pymupdf4llm
from langchain_community.document_loaders.parsers.pdf import extract_from_images_with_rapidocr
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph

# from langgraph.runtime import Runtime
from langgraph.types import (
	# Command,
	Send,
	StateSnapshot,
	# StreamWriter
)
from pdf2image import convert_from_path
from PIL.Image import Image
from pydantic import BaseModel, Field
from pymupdf import Document as PyMuDocument

from utils import PDF_DIR, FileMetadata, clean_text, find_files, is_text_corrupt, rprint


class DocStatus(BaseModel):
	"""Schema for the outcome of a document processing task.

	This `BaseModel` encapsulates the result of parsing a single file.
	It provides a standardized structure that includes a status flag (`is_parsed`)
	to indicate if the text extraction was successful (i.e., not corrupt) and
	the resulting `Document` object containing the metadata and content.

	Attributes:
	  content (str): The file's content.
	  metadata (dict): The file's metadata.
	  is_parsed (bool): The state of the parsing operation. `True` if the text extraction was successful (i.e., not corrupt), `False` otherwise.
	"""

	content: str = Field(description="The file's content.")
	metadata: dict = Field(description="The file's metadata, such as its name and path.")
	is_parsed: bool = Field(
		description="The state of the parsing operation. `True` if the text extraction was successful (i.e., not corrupt), `False` otherwise."
	)


def reduce_unparsed_docs(existing: list[DocStatus], new_docs: list[DocStatus]) -> list[DocStatus]:
	"""
	Reduces the list of unparsed documents by adding new ones or removing those that have been successfully parsed.

	This function maintains a list of `DocStatus` objects representing documents that have not yet been successfully parsed.
	It updates this list based on a list of `new_docs`.

	The logic is as follows:
	1.  It creates a dictionary `existing_map` mapping file paths to `DocStatus` objects from the `existing` list.
	2.  It iterates through the `new_docs`:
		*   If a document in `new_docs` is marked as parsed (`is_parsed=True`), it is removed from `existing_map` if present.
		*   If a document in `new_docs` is not parsed (`is_parsed=False`), it is added to or updated in `existing_map`.
	3.  Finally, it returns the values of `existing_map` as a list.

	Args:
		existing (list[DocStatus]): The current list of unparsed documents.
		new_docs (list[DocStatus]): A list of new `DocStatus` objects to process.

	Returns:
		list[DocStatus]: The updated list of unparsed documents.
	"""
	existing_map = {doc.metadata["path"]: doc for doc in existing}
	for doc in new_docs:
		if doc.is_parsed:
			existing_map.pop(doc.metadata["path"], None)
		else:
			existing_map[doc.metadata["path"]] = doc
	return list(existing_map.values())


class PDFLoaderState(BaseModel):
	"""Schema for the state of the graph.

	Attributes:
		parsed_docs (Annotated[list[DocStatus], add]): The list of documents that were parsed successfully. Defaults to an empty list.
		unparsed_docs (Annotated[list[DocStatus], reduce_unparsed_docs]): The list of documents that were not parsed. Defaults to an empty list.
		dir_path (Path | str): The path to the directory containing the PDF files.
	"""

	parsed_docs: Annotated[list[DocStatus], add] = Field(
		default=[], description="The list of documents that were parsed successfully."
	)
	unparsed_docs: Annotated[list[DocStatus], reduce_unparsed_docs] = Field(
		default=[], description="The list of documents that were not parsed."
	)
	dir_path: Path | str = Field(description="The path to the directory containing the PDF files.")


class SendState(BaseModel):
	"""Schema for the state of the `Send` object.

	Attributes:
		pdf2parse (FileMetadata | DocStatus): The document to parse.
	"""

	pdf2parse: FileMetadata | DocStatus = Field(description="The document to parse.")


def parallelize_parsing(state: PDFLoaderState) -> list[Send]:
	""""""
	findings: list[FileMetadata] = find_files(state.dir_path)

	return [Send("parse_with_pymupdf4llm", SendState(pdf2parse=f)) for f in findings]


def parse_with_pymupdf4llm(state: SendState) -> dict[Literal["parsed_docs", "unparsed_docs"], list[DocStatus]]:
	"""Loads, processes and assesses all PDF documents with `pymupdf4llm`.

	Args:
		state (SendState): The state of the `Send` object.

	Returns:
		dict[Literal["parsed_docs", "unparsed_docs"], list[DocStatus]]: A `dict` with two keys: `"parsed_docs"` and `"unparsed_docs"`.
		Where each key's value is either a list of `DocStatus` objects or `None`.
	"""

	assert isinstance(state.pdf2parse, FileMetadata)
	pymu_doc: PyMuDocument = pymupdf.open(state.pdf2parse.path)
	metadata: dict = {**pymu_doc.metadata, "path": state.pdf2parse.path} if pymu_doc.metadata else state.pdf2parse.model_dump()

	extracted_txt: str = pymupdf4llm.to_markdown(
		detect_bg_color=True,
		doc=pymu_doc,
		dpi=250,
		embed_images=False,
		extract_words=False,
		filename="",
		fontsize_limit=0,
		footer=False,
		force_text=True,
		graphics_limit=None,
		hdr_info=None,
		header=False,
		ignore_alpha=False,
		ignore_code=False,
		ignore_graphics=False,
		ignore_images=False,
		image_format="png",
		image_path="",
		image_size_limit=...,
		margins=0,
		page_chunks=False,
		page_height=None,
		page_separators=False,
		page_width=612,
		pages=None,
		show_progress=False,
		table_strategy="lines_strict",
		use_glyphs=False,
		write_images=False,
	)

	lowered_txt: str = extracted_txt.lower()
	desired_words: bool = "digitally" in lowered_txt or "signed" in lowered_txt or "date" in lowered_txt

	if is_text_corrupt(extracted_txt) or not desired_words:
		return {
			"parsed_docs": [],
			"unparsed_docs": [DocStatus(content=extracted_txt, metadata=metadata, is_parsed=False)],
		}
	else:
		return {
			"parsed_docs": [DocStatus(content=extracted_txt, metadata=metadata, is_parsed=True)],
			"unparsed_docs": [],
		}


def continue_or_ocr(state: PDFLoaderState) -> list[Send] | Literal["__end__"]:
	parallelize_ocr: list[Send] = [Send("parse_with_rapidocr", SendState(pdf2parse=f)) for f in state.unparsed_docs]

	return parallelize_ocr if state.unparsed_docs else "__end__"


def parse_with_rapidocr(state: SendState) -> dict[Literal["parsed_docs", "unparsed_docs"], list[DocStatus]]:
	""""""
	assert isinstance(state.pdf2parse, DocStatus)
	doc: DocStatus = state.pdf2parse

	# CONVERT PDF PAGES TO IMAGES
	pages2images: list[Image] = convert_from_path(doc.metadata["path"], fmt="png")

	extraction_output: str = extract_from_images_with_rapidocr(pages2images)  # type: ignore
	extracted_txt: str = clean_text(extraction_output)

	if is_text_corrupt(extracted_txt):
		return {
			"parsed_docs": [],
			"unparsed_docs": [DocStatus(content=extracted_txt, metadata=doc.metadata, is_parsed=False)],
		}
	else:
		return {
			"parsed_docs": [DocStatus(content=extracted_txt, metadata=doc.metadata, is_parsed=True)],
			"unparsed_docs": [DocStatus(content=extracted_txt, metadata=doc.metadata, is_parsed=True)],
		}


def build_graph() -> CompiledStateGraph:
	graph: StateGraph = StateGraph(PDFLoaderState)
	# Nodes
	graph.add_node(parse_with_pymupdf4llm)
	graph.add_node(parse_with_rapidocr)
	# Edges
	graph.add_conditional_edges(source=START, path=parallelize_parsing, path_map=["parse_with_pymupdf4llm"])
	graph.add_conditional_edges("parse_with_pymupdf4llm", continue_or_ocr, path_map=["parse_with_rapidocr", "__end__"])
	graph.add_edge("parse_with_rapidocr", END)
	# Compile
	return graph.compile(checkpointer=MemorySaver(), name="pdf_loader_graph")


if __name__ == "__main__":
	graph: CompiledStateGraph = build_graph()
	kickoff_state: PDFLoaderState = PDFLoaderState(dir_path=PDF_DIR)
	config: RunnableConfig = RunnableConfig(configurable={"thread_id": str(uuid4())[:5]})

	for event in graph.stream(kickoff_state, config=config, stream_mode="updates"):
		rprint(f"{event}\n\n")

	snapshot: StateSnapshot = graph.get_state(config)

	rprint(
		f"[bold sea_green1]> PARSED:[/] {len(snapshot.values['parsed_docs'])}",
		f"\n[bold red1]> UNPARSED:[/] {len(snapshot.values['unparsed_docs'])}",
	)
