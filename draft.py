"""
Loads pdf using PyMuPDF4LLM
"""

from pathlib import Path
from typing import Literal

import pymupdf.layout  # noqa: F401
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers.pdf import extract_from_images_with_rapidocr
from langchain_core.documents import Document
from langchain_pymupdf4llm import PyMuPDF4LLMParser
from PIL.Image import Image
from pydantic import BaseModel, Field

from utils import PDF_DIR, DocStatus, is_text_corrupt, rprint


class DocumentsState(BaseModel):
	"""Schema for the state of the graph.

	Attributes:
		parsed_docs (list[DocStatus] | None): The list of documents that were parsed successfully. Defaults to `None`.
		unparsed_docs (list[DocStatus] | None): The list of documents that were not parsed successfully. Defaults to `None`.
		dir_path (Path | str): The path to the directory containing the PDF files.
	"""

	parsed_docs: list[DocStatus] | None = Field(default=None, description="The list of documents that were parsed successfully.")
	unparsed_docs: list[DocStatus] | None = Field(default=None, description="The list of documents that were not parsed successfully.")
	dir_path: Path | str = Field(description="The path to the directory containing the PDF files.")


def parse_files(state: DocumentsState) -> dict[Literal["parsed_docs", "unparsed_docs"], list[DocStatus] | None]:
	"""Loads, processes and assesses all PDF documents with `langchain_pymupdf4llm.PyMuPDF4LLMParser`.

	Args:
		state (DocumentsState): The state of the graph.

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

	return {
		"parsed_docs": parsed_docs if parsed_docs else None,
		"unparsed_docs": unparsed_docs if unparsed_docs else None,
	}


def ocr_documents(state: DocumentsState):
	# corrupted_docs: list[DocStatus] = [doc for doc in documents if not doc.is_parsed]

	# TODO:
	# 1. Detectar que docs son los corruptos y recuperar los originales
	# 2. Convertir las páginas del pdf correspondientes al doc corrupto en imágenes
	# 	pages_images: list[Image] = convert_from_path(f_path, fmt="png")
	# 3. Extraer el texto de las imágenes
	# 	pages_text: str = extract_from_images_with_rapidocr(pages_images)  # type: ignore
	# 4. Limpiar el texto extraído
	# 	cleaned_text: str = clean_text(pages_text)

	return ...


if __name__ == "__main__":
	state: DocumentsState = DocumentsState(dir_path=PDF_DIR)
	docs: dict = parse_files(state)

	rprint(f"\n\n\n\n[bold sky_blue2]PARSED:[/] {len(docs['parsed_docs'])}", justify="center")
	for index, doc in enumerate(docs["parsed_docs"]):
		rprint(
			f"\n\n[bold sea_green1]> Metadata:[/]\n{doc.document.metadata}",
			f"\n\n[bold yellow]> Content:[/]\n[grey93]{doc.document.page_content}[/]",
			f"\n\n[bold cyan]{'===' * 15}[/]",
		)

	rprint(f"\n\n\n\n[bold orange1]UNPARSED:[/] {len(docs['unparsed_docs'])}", justify="center")
	for index, doc in enumerate(docs["unparsed_docs"]):
		rprint(
			f"\n\n[bold sea_green1]> Metadata:[/]\n{doc.document.metadata}",
			f"\n\n[bold yellow]> Content:[/]\n[grey93]{doc.document.page_content}[/]",
			f"\n\n[bold cyan]{'===' * 15}[/]",
		)
