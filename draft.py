"""
Loads pdf using PyMuPDF4LLM + RapidOCR

---
`pymupdf4llm.to_markdown` parameters:
- *
- detect_bg_color: bool | Unknown = True
- doc: Unknown
- dpi: int | Unknown = 150
- embed_images: bool | Unknown = False
- extract_words: bool | Unknown = False
- filename: str | Unknown = ''
- fontsize_limit: int | Unknown = 3
- footer: bool | Unknown = True
- force_text: bool | Unknown = True
- graphics_limit: Unknown | None = None
- hdr_info: Unknown | None = None
- header: bool | Unknown = True
- ignore_alpha: bool | Unknown = False
- ignore_code: bool | Unknown = False
- ignore_graphics: bool | Unknown = False
- ignore_images: bool | Unknown = False
- image_format: str | Unknown = 'png'
- image_path: str | Unknown = ''
- image_size_limit: float | Unknown = ...
- margins: int | Unknown = 0
- page_chunks: bool | Unknown = False
- page_height: Unknown | None = None
- page_separators: bool | Unknown = False
- page_width: int | Unknown = 612
- pages: Unknown | None = None
- show_progress: bool | Unknown = False
- table_strategy: str | Unknown = 'lines_strict'
- use_glyphs: bool | Unknown = False
- write_images: bool | Unknown = False

**PyMuPDF Layout and parameter caveats**

[Caveats:]("https://pymupdf.readthedocs.io/en/latest/pymupdf-layout/index.html#pymupdf-layout-and-parameter-caveats") PyMuPDF Layout uses PyMuPDF4LLM for its interface. However, if you have imported `Layout` then the following caveats apply to the method parameters:

- `dpi`
- `embed_images`
- `extract_words` (postponed)
- `filename`
- `footer`
- `header`
- `ignore_code`
- `image_format`
- `image_path`
- `page_chunks` (postponed)
- `page_height` (postponed)
- `page_separators` (postponed)
- `page_width` (postponed)
- `pages`
- `show_progress` (postponed)
- `write_images`
"""

from operator import add
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

import pymupdf.layout  # noqa: F401
import pymupdf4llm
from langchain_community.document_loaders.parsers.pdf import extract_from_images_with_rapidocr
from langchain_core.documents import Document as LCDocument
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
from pymupdf import Document as PyMuDocument
from rich.progress import track

from utils import PDF_DIR, DocStatus, FileMetadata, clean_text, find_files, is_text_corrupt, rprint


class PDFLoaderState(BaseModel):
	"""Schema for the state of the graph.

	Attributes:
		parsed_docs (Annotated[list[DocStatus], add]): The list of documents that were parsed successfully. Defaults to an empty list.
		unparsed_docs (list[DocStatus]): The list of documents that were not parsed. Defaults to an empty list.
		dir_path (Path | str): The path to the directory containing the PDF files.
	"""

	parsed_docs: Annotated[list[DocStatus], add] = Field(
		default=[], description="The list of documents that were parsed successfully."
	)
	unparsed_docs: list[DocStatus] = Field(default=[], description="The list of documents that were not parsed.")
	dir_path: Path | str = Field(description="The path to the directory containing the PDF files.")


def parse_with_pymupdf4llm(state: PDFLoaderState) -> dict[Literal["parsed_docs", "unparsed_docs"], list[DocStatus]]:
	"""Loads, processes and assesses all PDF documents with `pymupdf4llm`.

	Args:
		state (PDFLoaderState): The state of the graph.

	Returns:
		dict[Literal["parsed_docs", "unparsed_docs"], list[DocStatus]]: A `dict` with two keys: `"parsed_docs"` and `"unparsed_docs"`.
		Where each key's value is either a list of `DocStatus` objects or `None`.
	"""

	findings: list[FileMetadata] = find_files(state.dir_path)
	parsed_docs: list[DocStatus] = []
	unparsed_docs: list[DocStatus] = []

	for f in findings:
		pymu_doc: PyMuDocument = pymupdf.open(f.path)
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
		desired_words: bool = "digitally" in lowered_txt or "signed" in lowered_txt or "date" in lowered_txt

		if is_text_corrupt(extracted_txt) or not desired_words:
			unparsed_docs.append(DocStatus(content=extracted_txt, metadata=metadata, is_parsed=False))
		else:
			parsed_docs.append(DocStatus(content=extracted_txt, metadata=metadata, is_parsed=True))

	return {"parsed_docs": parsed_docs, "unparsed_docs": unparsed_docs}


def continue_or_ocr(state: PDFLoaderState) -> Literal["parse_with_rapidocr", "__end__"]:
	return "parse_with_rapidocr" if state.unparsed_docs else "__end__"


def parse_with_rapidocr(state: PDFLoaderState) -> dict[Literal["parsed_docs", "unparsed_docs"], list[DocStatus]]:
	""""""
	docs2ocr: list[DocStatus] | list = state.unparsed_docs if state.unparsed_docs else []
	ocr_docs: list[DocStatus] = []
	unocr_docs: list[DocStatus] = []

	for doc in track(docs2ocr, description="📂 [bold yellow1]OCRing PDFs[/]", total=len(docs2ocr)):
		# CONVERT PDF PAGES TO IMAGES
		pages2images: list[Image] = convert_from_path(doc.metadata["path"], fmt="png")

		extraction_output: str = extract_from_images_with_rapidocr(pages2images)  # type: ignore
		extracted_txt: str = clean_text(extraction_output)

		if is_text_corrupt(extracted_txt):
			unocr_docs.append(DocStatus(content=extracted_txt, metadata=doc.metadata, is_parsed=False))
		else:
			ocr_docs.append(DocStatus(content=extracted_txt, metadata=doc.metadata, is_parsed=True))

	return {"parsed_docs": ocr_docs, "unparsed_docs": unocr_docs}


def build_graph() -> CompiledStateGraph:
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
