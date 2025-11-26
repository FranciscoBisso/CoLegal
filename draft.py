"""
Loads pdf using PyMuPDF4LLM
"""

from operator import add
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

import pymupdf.layout  # noqa: F401
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers.pdf import extract_from_images_with_rapidocr
from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from langchain_pymupdf4llm import PyMuPDF4LLMParser
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph

# from langgraph.runtime import Runtime
from langgraph.types import (
	# Command,
	# Send,
	StateSnapshot,
	# StreamWriter
)
from pdf2image import convert_from_path
from PIL.Image import Image
from pydantic import BaseModel, Field
from rich.progress import track

from utils import PDF_DIR, DocStatus, clean_text, is_text_corrupt, rprint


class PDFLoaderState(BaseModel):
	"""Schema for the state of the graph.

	Attributes:
		parsed_docs (Annotated[list[DocStatus], add]): The list of documents that were parsed successfully. Defaults to an empty list.
		unparsed_docs (list[DocStatus]): The list of documents that were not parsed. Defaults to an empty list.
		dir_path (Path | str): The path to the directory containing the PDF files.
	"""

	parsed_docs: Annotated[list[DocStatus], add] = Field(default=[], description="The list of documents that were parsed successfully.")
	unparsed_docs: list[DocStatus] = Field(default=[], description="The list of documents that were not parsed.")
	dir_path: Path | str = Field(description="The path to the directory containing the PDF files.")


def parse_pdf(state: PDFLoaderState) -> dict[Literal["parsed_docs", "unparsed_docs"], list[DocStatus]]:
	"""Loads, processes and assesses all PDF documents with `langchain_pymupdf4llm.PyMuPDF4LLMParser`.

	Args:
		state (PDFLoaderState): The state of the graph.

	Returns:
		dict[Literal["parsed_docs", "unparsed_docs"], list[DocStatus]]: A `dict` with two keys: `"parsed_docs"` and `"unparsed_docs"`.
		Where each key's value is either a list of `DocStatus` objects or `None`.
	"""

	parser: GenericLoader = GenericLoader.from_filesystem(
		glob="*.pdf",
		parser=PyMuPDF4LLMParser(mode="single", pages_delimiter="\n\f"),
		path=state.dir_path,
		show_progress=True,
	)
	loaded_docs: list[Document] = parser.load()

	parsed_docs: list[DocStatus] = []
	unparsed_docs: list[DocStatus] = []
	for d in loaded_docs:
		if is_text_corrupt(d.page_content):
			unparsed_docs.append(DocStatus(is_parsed=False, document=d))
		else:
			parsed_docs.append(DocStatus(is_parsed=True, document=d))

	return {"parsed_docs": parsed_docs, "unparsed_docs": unparsed_docs}


def continue_or_ocr(state: PDFLoaderState) -> Literal["ocr_pdf", "__end__"]:
	if state.unparsed_docs:
		return "ocr_pdf"

	return "__end__"


def ocr_pdf(state: PDFLoaderState) -> dict[Literal["parsed_docs", "unparsed_docs"], list[DocStatus]]:
	""""""
	docs2ocr: list[DocStatus] | list = state.unparsed_docs if state.unparsed_docs else []
	ocr_docs: list[DocStatus] = []
	unocr_docs: list[DocStatus] = []

	for element in track(docs2ocr, description="📂 [bold yellow1]OCRing PDFs[/]", total=len(docs2ocr)):
		# CONVERT PDF PAGES TO IMAGES
		pages_images: list[Image] = convert_from_path(element.document.metadata["file_path"], fmt="png")

		pages_text: str = extract_from_images_with_rapidocr(pages_images)  # type: ignore
		content: str = clean_text(pages_text)

		file_doc: Document = Document(metadata=element.document.metadata, page_content=content)
		if is_text_corrupt(content):
			unocr_docs.append(DocStatus(is_parsed=False, document=file_doc))
		else:
			ocr_docs.append(DocStatus(is_parsed=True, document=file_doc))

	return {"parsed_docs": ocr_docs, "unparsed_docs": unocr_docs}


def build_graph() -> CompiledStateGraph:
	graph: StateGraph = StateGraph(PDFLoaderState)
	# Nodes
	graph.add_node(parse_pdf)
	# graph.add_node(continue_or_ocr)
	graph.add_node(ocr_pdf)
	# Edges
	graph.add_edge(START, "parse_pdf")
	graph.add_conditional_edges("parse_pdf", continue_or_ocr)
	graph.add_edge("ocr_pdf", END)
	return graph.compile(checkpointer=MemorySaver(), name="pdf_loader_graph")


if __name__ == "__main__":
	graph: CompiledStateGraph = build_graph()
	kickoff_state: PDFLoaderState = PDFLoaderState(dir_path=PDF_DIR)
	config = RunnableConfig(configurable={"thread_id": str(uuid4())[:5]})

	for event in graph.stream(kickoff_state, config=config, stream_mode="updates"):
		rprint(f"{event}\n\n")

	snapshot: StateSnapshot = graph.get_state(config)
	# rprint(snapshot.values["parsed_docs"], f"[bold orange1]PARSED:[/] {len(snapshot.values['parsed_docs'])}")
	rprint(
		f"[bold sea_green1]> PARSED:[/] {len(snapshot.values['parsed_docs'])}",
		f"\n[bold red1]> UNPARSED:[/] {len(snapshot.values['unparsed_docs'])}",
	)
