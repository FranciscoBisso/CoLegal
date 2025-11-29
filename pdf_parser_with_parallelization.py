"""PDF processing module using PyMuPDF4LLM and RapidOCR with parallel execution.

This module defines a LangGraph-based workflow for parsing PDF documents.
It first attempts to extract text using PyMuPDF4LLM.
If the extraction is deemed corrupt or insufficient,
it falls back to OCR using RapidOCR.
The processing is parallelized for efficiency.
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
	Send,
	StateSnapshot,
	# Command,
	# StreamWriter
)
from pdf2image import convert_from_path
from PIL.Image import Image
from pydantic import BaseModel, Field
from pymupdf import Document as PyMuDocument

from utils import PDF_DIR, DocStatus, FileMetadata, clean_text, find_files, is_text_corrupt, rprint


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
		parsed_docs (list[DocStatus]): A list of documents that have been successfully parsed.
			Accumulated using the `add` operator.
		unparsed_docs (list[DocStatus]): A list of documents that have not yet been successfully
			parsed. Managed by the `reduce_unparsed_docs` reducer.
		dir_path (Path | str): The directory path where PDF files are located.
	"""

	parsed_docs: Annotated[list[DocStatus], add] = Field(
		default=[], description="The list of documents that were parsed successfully."
	)
	unparsed_docs: Annotated[list[DocStatus], reduce_unparsed_docs] = Field(
		default=[], description="The list of documents that were not parsed."
	)
	dir_path: Path | str = Field(description="The path to the directory containing the PDF files.")


class SendState(BaseModel):
	"""Represents the payload sent to parsing nodes.

	Attributes:
		pdf2parse (FileMetadata | DocStatus): The file metadata or document status object to be processed.
	"""

	pdf2parse: FileMetadata | DocStatus = Field(description="The document to parse.")


# NODES
def parallelize_parsing(state: PDFLoaderState) -> list[Send]:
	"""Generates parallel parsing tasks for all found PDF files.

	Scans the directory specified in the state for PDF files and creates
	a `Send` object for each file to be processed by the `parse_with_pymupdf4llm` node.

	Args:
		state: The current state of the PDF loader graph.

	Returns:
		A list of `Send` objects, each triggering a parsing task.
	"""
	findings: list[FileMetadata] = find_files(state.dir_path)

	return [Send("parse_with_pymupdf4llm", SendState(pdf2parse=f)) for f in findings]


def parse_with_pymupdf4llm(state: SendState) -> dict[Literal["parsed_docs", "unparsed_docs"], list[DocStatus]]:
	"""Parses a PDF file using PyMuPDF4LLM.

	Extracts text from the PDF and converts it to Markdown. It checks the
	extracted text for corruption or missing key terms to determine success.

	Args:
		state: The input state containing the file metadata to parse.

	Returns:
		A dictionary containing lists of 'parsed_docs' and 'unparsed_docs'.
		If successful, the document is added to 'parsed_docs'. If failed,
		it is added to 'unparsed_docs'.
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
	desired_words: list[str] = ["digitally", "signed", "date"]
	has_keywords: bool = any(word in lowered_txt for word in desired_words)

	if is_text_corrupt(extracted_txt) or not has_keywords:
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
	"""Determines the next step in the workflow: OCR or finish.

	Checks if there are any unparsed documents remaining. If so, it schedules
	them for OCR processing using RapidOCR. Otherwise, it terminates the workflow.

	Args:
		state: The current state of the PDF loader graph.

	Returns:
		A list of `Send` objects for OCR tasks if unparsed docs exist,
		otherwise the string "__end__".
	"""
	parallelize_ocr: list[Send] = [Send("parse_with_rapidocr", SendState(pdf2parse=f)) for f in state.unparsed_docs]

	return parallelize_ocr if state.unparsed_docs else "__end__"


def parse_with_rapidocr(state: SendState) -> dict[Literal["parsed_docs", "unparsed_docs"], list[DocStatus]]:
	"""Parses a PDF file using RapidOCR.

	Converts PDF pages to images and performs OCR to extract text.
	It validates the extracted text to determine if the parsing was successful.

	Args:
		state: The input state containing the document to parse.

	Returns:
		A dictionary containing lists of 'parsed_docs' and 'unparsed_docs'.
		The document is categorized based on the success of the OCR and validation.
	"""
	assert isinstance(state.pdf2parse, DocStatus)
	doc: DocStatus = state.pdf2parse

	# CONVERT PDF PAGES TO IMAGES
	pages2images: list[Image] = convert_from_path(doc.metadata["path"], fmt="png")

	extraction_output: str = extract_from_images_with_rapidocr(pages2images)  # type: ignore
	extracted_txt: str = clean_text(extraction_output)

	lowered_txt: str = extracted_txt.lower()
	desired_words: list[str] = ["digitally", "signed", "date"]
	has_keywords: bool = any(word in lowered_txt for word in desired_words)

	if is_text_corrupt(extracted_txt) or not has_keywords:
		return {
			"parsed_docs": [],
			"unparsed_docs": [DocStatus(content=extracted_txt, metadata=doc.metadata, is_parsed=False)],
		}
	else:
		return {
			"parsed_docs": [DocStatus(content=extracted_txt, metadata=doc.metadata, is_parsed=True)],
			"unparsed_docs": [DocStatus(content=extracted_txt, metadata=doc.metadata, is_parsed=True)],
		}


# COMPILE GRAPH
def build_graph() -> CompiledStateGraph:
	"""Constructs and compiles the state graph for PDF processing.

	Defines the nodes (PyMuPDF parsing, RapidOCR) and edges (conditional routing)
	of the LangGraph workflow.

	Returns:
		The compiled graph (`CompiledStateGraph`) ready for execution.
	"""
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
		f"\n\n[bold sea_green1]> PARSED:[/] {len(snapshot.values['parsed_docs'])}",
	)
	for i, d in enumerate(snapshot.values["parsed_docs"]):
		rprint(
			f"\n[bold light_coral]> DOC N°:[/] [bold grey93]{i}[/]",
			f"\n[bold sky_blue2]> METADATA:[/] [grey93]{d.metadata['title']}[/]",
			f"\n[bold yellow]> CONTENT:[/]\n[grey93]{d.content}[/]",
			f"\n\n[bold cyan]{'===' * 15}[/]",
		)

	rprint(
		f"\n\n\n\n[bold red1]> UNPARSED:[/] {len(snapshot.values['unparsed_docs'])}",
	)
	for i, d in enumerate(snapshot.values["unparsed_docs"]):
		rprint(
			f"\n[bold light_coral]> DOC N°:[/] [bold grey74]{i}[/]",
			f"\n[bold sky_blue2]> METADATA:[/] [grey74]{d.metadata['title']}[/]",
			f"\n[bold yellow]> CONTENT:[/]\n[grey74]{d.content}[/]",
			f"\n\n[bold cyan]{'===' * 15}[/]",
		)
