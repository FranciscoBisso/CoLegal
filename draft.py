"""
Loads pdf using PyMuPDF4LLM
"""

from pathlib import Path

import pymupdf.layout  # noqa: F401
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers.pdf import extract_from_images_with_rapidocr
from langchain_core.documents import Document
from langchain_pymupdf4llm import PyMuPDF4LLMParser
from PIL.Image import Image

from utils import PDF_DIR, DocStatus, is_text_corrupt, rprint


def parse_files(dir_path: Path | str) -> list[DocStatus]:
	"""Loads, processes and assesses all PDF documents from a directory with `langchain_pymupdf4llm.PyMuPDF4LLMParser`.

	Args:
		dir_path (Path | str): The path to the directory containing the PDF files.

	Returns:
		list[DocStatus]: A list of `DocStatus` objects. Each object indicates whether the document parsing was successful (`is_parsed`) and contains the `Document` object with its content and metadata.
	"""

	parser: GenericLoader = GenericLoader.from_filesystem(
		glob="*.pdf",
		parser=PyMuPDF4LLMParser(mode="single", pages_delimiter="\n\f"),
		path=dir_path,
		show_progress=True,
	)
	loaded_docs: list[Document] = parser.load()

	parsed_docs: list[DocStatus] = []

	for d in loaded_docs:
		parsed_docs.append(DocStatus(is_parsed=not is_text_corrupt(d.page_content), document=d))

	return parsed_docs


def ocr_documents(documents: list[DocStatus]) -> list[DocStatus]:
	corrupted_docs: list[DocStatus] = [doc for doc in documents if not doc.is_parsed]

	# TODO:
	# 1. Detectar que docs son los corruptos y recuperar los originales
	# 2. Convertir las páginas del pdf correspondientes al doc corrupto en imágenes
	# 	pages_images: list[Image] = convert_from_path(f_path, fmt="png")
	# 3. Extraer el texto de las imágenes
	# 	pages_text: str = extract_from_images_with_rapidocr(pages_images)  # type: ignore
	# 4. Limpiar el texto extraído
	# 	cleaned_text: str = clean_text(pages_text)

	return documents


if __name__ == "__main__":
	docs: list[DocStatus] = parse_files(PDF_DIR)
	for index, doc in enumerate(docs):
		rprint(
			f"\n[bold sky_blue2]> DOC N°:[/] [bold grey93]{index}[/]",
			f"\n\n[bold light_coral]> PARSED:[/] [bold grey93]{str(doc.is_parsed).upper()}[/]",
			f"\n\n[bold sea_green1]> METADATA:[/] {doc.document.metadata}",
			f"\n\n[bold yellow]> CONTENT:[/]\n[grey93]{doc.document.page_content}[/]",
			f"\n\n[bold cyan]{'===' * 15}[/]",
		)
