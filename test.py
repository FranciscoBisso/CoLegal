"""
Loads pdf using PyMuPDF4LLM
"""

from pathlib import Path

import pymupdf.layout
import pymupdf4llm
from langchain_core.documents import Document

from utils import PDF_DIR, DocStatus, FileMetadata, files_finder, is_text_corrupt, rprint, text_cleaner


def parse_files(dir_path: Path | str) -> list[DocStatus]:
	"""Loads and processes all PDF documents from a directory with **PyMuPDF4LLM**.

	This function finds all PDF files in the specified directory.
	Then, it cleans the content of each document and assesses whether the text is corrupt.

	Args:
	  dir_path (Path | str): The path to the directory containing the PDF files.

	Returns:
	  list[DocStatus]: A list of `DocStatus` objects. Each object indicates whether the document parsing was successful (`is_parsed`) and contains the `Document` object with its content and metadata.
	"""
	dir_path = Path(dir_path)

	findings: list[FileMetadata] = files_finder(dir_path, file_type="pdf")

	parsed_docs: list[DocStatus] = []
	for f in findings:
		pymupdf_doc: pymupdf.Document = pymupdf.open(f.path)
		md_content: str = pymupdf4llm.to_markdown(
			pymupdf_doc,
			header=False,
			footer=False,
			pages=None,
			write_images=False,
			embed_images=False,
			image_path="",
			image_format="png",
			filename="",
			force_text=True,
			page_chunks=False,
			page_separators=False,
			dpi=350,
			ocr_dpi=400,  # pyrefly: ignore
			page_width=612,
			page_height=None,
			ignore_code=False,
			show_progress=False,
			use_ocr=True,  # pyrefly: ignore
		)
		candidate = Document(page_content=text_cleaner(md_content), metadata=f.model_dump())
		parsed_docs.append(DocStatus(is_parsed=not is_text_corrupt(candidate.page_content), document=candidate))

	return parsed_docs


if __name__ == "__main__":
	docs: list[DocStatus] = parse_files(PDF_DIR)
	for index, doc in enumerate(docs):
		rprint(
			f"\n[bold sky_blue2]> DOC N°:[/] [bold grey93]{index}[/]",
			f"\n\n[bold light_coral]> PARSED:[/] [bold grey93]{str(doc.is_parsed).upper()}[/]",
			f"\n\n[bold sea_green1]> FILENAME:[/] [bold grey93]{doc.document.metadata['name']}[/]",
			f"\n\n[bold yellow]> CONTENT:[/]\n[grey93]{doc.document.page_content}[/]",
			f"\n\n[bold cyan]{'===' * 15}[/]",
		)
