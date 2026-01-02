"""Sequential PDF processing module using PyMuPDF4LLM and RapidOCR.

This module defines a LangGraph-based workflow for parsing PDF documents sequentially.
It first attempts to extract text using PyMuPDF4LLM. If the extraction is
deemed corrupt or insufficient, it falls back to OCR using RapidOCR.
Unlike the parallel version, this processes documents one by one or in a single batch.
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
	# Send,
	StateSnapshot,
	# StreamWriter
)
from pdf2image import convert_from_path
from PIL.Image import Image
from pydantic import BaseModel, Field
from rich.progress import track

from utils import PDF_DIR, DocStatus, FileMetadata, clean_text, find_files, is_text_corrupt, rprint


class PDFLoaderState(BaseModel):
	"""Represents the state of the PDF loading and parsing graph.

	Attributes:
		parsed_docs (Annotated[list[DocStatus], add]): A list of documents that have been successfully parsed.
			Accumulated using the `add` operator.
		unparsed_docs (list[DocStatus]): A list of documents that have not yet been successfully
			parsed.
		dir_path (Path | str): The directory path where PDF files are located.
	"""

	parsed_docs: Annotated[list[DocStatus], add] = Field(
		default=[], description="The list of documents that were parsed successfully."
	)
	unparsed_docs: list[DocStatus] = Field(default=[], description="The list of documents that were not parsed.")
	dir_path: Path | str = Field(description="The path to the directory containing the PDF files.")


def parse_with_pymupdf4llm(state: PDFLoaderState) -> dict[Literal["parsed_docs", "unparsed_docs"], list[DocStatus]]:
	"""Parses all found PDF files using PyMuPDF4LLM.

	Scans the directory for PDFs, extracts text, and converts it to Markdown.
	It checks the extracted text for corruption or missing key terms to determine success.
	Documents are categorized into `'parsed_docs'` and `'unparsed_docs'`.

	Args:
		state: The current state of the graph containing the directory path.

	Returns:
		A dictionary containing lists of `'parsed_docs'` and `'unparsed_docs'`.
	"""

	findings: list[FileMetadata] = find_files(state.dir_path)
	parsed_docs: list[DocStatus] = []
	unparsed_docs: list[DocStatus] = []

	for f in findings:
		with pymupdf.open(f.path) as pymu_doc:
			metadata: dict = {**pymu_doc.metadata, "path": f.path} if pymu_doc.metadata else f.model_dump()
			extracted_txt: str = pymupdf4llm.to_markdown(
				detect_bg_color=True,
				doc=pymu_doc,
				dpi=150,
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
			unparsed_docs.append(DocStatus(content=extracted_txt, metadata=metadata, is_parsed=False))
		else:
			parsed_docs.append(DocStatus(content=extracted_txt, metadata=metadata, is_parsed=True))

	return {"parsed_docs": parsed_docs, "unparsed_docs": unparsed_docs}


def continue_or_ocr(state: PDFLoaderState) -> Literal["parse_with_rapidocr", "__end__"]:
	"""Determines the next step in the workflow: OCR or finish.

	Checks if there are any unparsed documents remaining.
	If so, it routes to the OCR node. Otherwise, it terminates the workflow.

	Args:
		state: The current state of the PDF loader graph.

	Returns:
		The name of the next node (`"parse_with_rapidocr"`) or `"__end__"`.
	"""
	return "parse_with_rapidocr" if state.unparsed_docs else "__end__"


def parse_with_rapidocr(state: PDFLoaderState) -> dict[Literal["parsed_docs", "unparsed_docs"], list[DocStatus]]:
	"""Parses remaining unparsed PDF files using RapidOCR.

	Iterates through the list of unparsed documents,
	converts pages to images, and performs OCR to extract text.
	It validates the extracted text to determine if the parsing was successful.

	Args:
		state: The current state of the graph containing unparsed documents.

	Returns:
		A dictionary containing lists of `'parsed_docs'` and `'unparsed_docs'`.
	"""
	docs2ocr: list[DocStatus] | list = state.unparsed_docs if state.unparsed_docs else []
	ocr_docs: list[DocStatus] = []
	unocr_docs: list[DocStatus] = []

	for doc in track(docs2ocr, description="📂 [bold yellow1]OCRing PDFs[/]", total=len(docs2ocr)):
		# CONVERT PDF PAGES TO IMAGES
		pages2images: list[Image] = convert_from_path(doc.metadata["path"], fmt="png")

		extraction_output: str = extract_from_images_with_rapidocr(pages2images)  # type: ignore
		extracted_txt: str = clean_text(extraction_output)
		lowered_txt: str = extracted_txt.lower()
		desired_words: list[str] = ["digitally", "signed", "date"]
		has_keywords: bool = any(word in lowered_txt for word in desired_words)

		if is_text_corrupt(extracted_txt) or not has_keywords:
			unocr_docs.append(DocStatus(content=extracted_txt, metadata=doc.metadata, is_parsed=False))
		else:
			ocr_docs.append(DocStatus(content=extracted_txt, metadata=doc.metadata, is_parsed=True))

	return {"parsed_docs": ocr_docs, "unparsed_docs": unocr_docs}


def build_parser_graph() -> CompiledStateGraph:
	"""Constructs and compiles the state graph for PDF processing.

	Defines the nodes (PyMuPDF parsing, RapidOCR) and edges (conditional routing)
	of the LangGraph workflow.

	Returns:
		The compiled `StateGraph` ready for execution.
	"""
	graph: StateGraph = StateGraph(PDFLoaderState)
	# Nodes
	graph.add_node(parse_with_pymupdf4llm)
	graph.add_node(parse_with_rapidocr)
	# Edges
	graph.add_edge(START, "parse_with_pymupdf4llm")
	graph.add_conditional_edges("parse_with_pymupdf4llm", continue_or_ocr)
	graph.add_edge("parse_with_rapidocr", END)
	# Compile
	return graph.compile(checkpointer=MemorySaver(), name="pdf_loader_graph")


if __name__ == "__main__":
	graph: CompiledStateGraph = build_parser_graph()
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
