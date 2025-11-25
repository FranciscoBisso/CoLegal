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
			doc=pymupdf_doc,
			dpi=350,
			embed_images=False,
			filename="",
			footer=False,
			force_text=True,
			header=False,
			image_path="",
			image_format="png",
			ignore_code=False,
			ocr_dpi=400,  # pyrefly: ignore
			page_chunks=False,
			page_height=None,
			page_separators=False,
			page_width=612,
			pages=None,
			show_progress=True,
			use_ocr=True,  # pyrefly: ignore
			write_images=False,
			#
			# ALTERNATIVE PARAMS
			# detect_bg_color=True,
			# doc=pymupdf_doc,
			# dpi=350,
			# embed_images=False,
			# extract_words=False,
			# filename=None,
			# fontsize_limit=0,
			# footer=None,
			# force_text=True,
			# graphics_limit=None,
			# hdr_info=None,
			# header=None,
			# ignore_alpha=False,
			# ignore_code=False,
			# ignore_graphics=False,
			# ignore_images=False,
			# image_path="",
			# image_format="png",
			# image_size_limit=0.0,
			# margins=[0.0, 0.0, 0.0, 0.0],
			# page_chunks=False,
			# page_separators=False,
			# page_height=None,
			# page_width=612,
			# pages=None,
			# show_progress=True,
			# table_strategy="lines_strict",
			# use_glyphs=False,
			# write_images=False,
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
