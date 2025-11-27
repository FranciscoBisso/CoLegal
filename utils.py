"""
Utility functions for PDF loaders
"""

# GENERAL IMPORTS
import re
from pathlib import Path
from typing import Literal, Union, cast

# SPECIFIC IMPORTS
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from rich.console import Console
from rich.progress import track
from rich.theme import Theme

# RICH CUSTOM THEME
custom_theme = Theme({
	# Colores base y utilidades de rich
	"none": "none",
	"reset": "not bold not dim not italic not underline not blink not blink2 not reverse not conceal not strike default on default",
	"italic": "italic",
	"underline": "underline",
	"dim": "dim",
	"reverse": "reverse",
	"strike": "strike",
	"blink": "blink",
	"blink2": "blink2",
	# --- Mapeo de Colores Específicos de Tu Tema VS Code (ahora con aproximaciones de nombres de rich) ---
	# "Strings" (tan) -> #d9a994 (RGB 217,169,148) -> Más cercano en rich: 'tan' (#d7af87)
	"repr.str": "tan",
	"json.str": "not bold not italic tan",
	# "Regular Expression constant" (red tan) -> #de7e7e (RGB 222,126,126) -> Más cercano en rich: 'red3' (#d70000)
	"inspect.error": "bold red3",
	"traceback.error": "italic red3",
	"traceback.error_range": "bold not dim underline red3",
	# "Comment" (dark green) -> #7cad65 (RGB 124,173,101) -> Más cercano en rich: 'dark_sea_green' (#87af87)
	"comment": "dark_sea_green",
	"inspect.doc": "dim dark_sea_green",
	"log.path": "dim dark_sea_green",
	"markdown.code_block": "dark_sea_green on black",
	# "Function declarations" (light yellow) -> #e5e5aa (RGB 229,229,170) -> Más cercano en rich: 'light_yellow3' (#d7d7af)
	"inspect.callable": "bold light_yellow3",
	"inspect.def": "italic light_yellow3",
	"markdown.h1": "bold light_yellow3",
	"markdown.h2": "bold underline light_yellow3",
	"markdown.h3": "bold light_yellow3",
	"markdown.h4": "bold dim light_yellow3",
	"markdown.h5": "underline light_yellow3",
	"markdown.h6": "italic light_yellow3",
	"markdown.h7": "dim italic light_yellow3",
	# "Types declaration and references" (mint green) -> #58d1b9 (RGB 88,209,185) -> Más cercano en rich: 'aquamarine3' (#5fd7af)
	"inspect.class": "italic aquamarine3",
	"inspect.type": "italic aquamarine3",
	"repr.tag_name": "bold aquamarine3",
	# "Object keys, TS grammar specific" (teal) -> #8ed8ff (RGB 142,216,255) -> Más cercano en rich: 'sky_blue1' (#87d7ff)
	"json.key": "bold sky_blue1",
	"repr.attrib_name": "not italic sky_blue1",
	# "Constants and enums" (blue) -> #4FC1FF (RGB 79,193,255) -> Más cercano en rich: 'dodger_blue1' (#0087ff)
	"repr.number": "bold not italic green",
	"json.number": "bold not italic green",
	"repr.ipv4": "bold dodger_blue1",
	"repr.ipv6": "bold dodger_blue1",
	"repr.eui48": "bold dodger_blue1",
	"repr.eui64": "bold dodger_blue1",
	# "Storage Labels" (dark blue - keywords, operators, etc.) -> #63abe5 (RGB 99,171,229) -> Más cercano en rich: 'cornflower_blue' (#5f87ff)
	"bold": "cornflower_blue",
	"logging.keyword": "bold cornflower_blue",
	"code": "bold cornflower_blue on black",
	"markdown.code": "bold cornflower_blue on black",
	# "Control flow / Special keywords" (purple) -> #d990d3 (RGB 217,144,211) -> Más cercano en rich: 'orchid' (#d75fd7)
	"repr.call": "bold orchid",
	"repr.bool_true": "italic orchid",
	"json.bool_true": "italic orchid",
	"repr.none": "italic orchid",
	"json.null": "italic orchid",
	"repr.bool_false": "italic orchid",
	"json.bool_false": "italic orchid",
	# --- Otros estilos de rich ajustados a tus colores existentes (ahora con nombres de rich) ---
	# Barras de progreso
	"bar.complete": "orchid",
	"bar.pulse": "orchid",
	"bar.finished": "dark_sea_green",
	# Layout y árboles
	"layout.tree.column": "not dim cornflower_blue",
	"layout.tree.row": "not dim red3",
	"scope.border": "cornflower_blue",
	"scope.equals": "red3",
	"scope.key": "italic sky_blue1",
	"scope.key.special": "dim italic sky_blue1",
	# Live display
	"live.ellipsis": "bold red3",
	# Logging
	"log.level": "none",
	"log.message": "none",
	"log.time": "dim sky_blue1",
	# Niveles de logging específicos
	"logging.level.critical": "bold reverse red3",
	"logging.level.debug": "dark_sea_green",
	"logging.level.error": "bold red3",
	"logging.level.info": "cornflower_blue",
	"logging.level.notset": "dim",
	"logging.level.warning": "light_yellow3",
	# Markdown
	"markdown.block_quote": "orchid",
	"markdown.em": "italic",
	"markdown.emph": "italic",
	"markdown.hr": "light_yellow3",
	"markdown.item": "none",
	"markdown.item.bullet": "bold light_yellow3",
	"markdown.item.number": "bold light_yellow3",
	"markdown.link": "cornflower_blue",
	"markdown.link_url": "underline cornflower_blue",
	"markdown.list": "sky_blue1",
	"markdown.paragraph": "none",
	"markdown.s": "strike",
	"markdown.strong": "bold",
	"markdown.text": "none",
	# Progress bar
	"progress.data.speed": "red3",
	"progress.description": "none",
	"progress.download": "dark_sea_green",
	"progress.elapsed": "light_yellow3",
	"progress.filesize": "dark_sea_green",
	"progress.filesize.total": "dark_sea_green",
	"progress.percentage": "orchid",
	"progress.remaining": "sky_blue1",
	"progress.spinner": "dark_sea_green",
	# Prompt
	"prompt": "none",
	"prompt.choices": "bold orchid",
	"prompt.default": "bold sky_blue1",
	"prompt.invalid": "red3",
	"prompt.invalid.choice": "red3",
	# Repr
	"repr.attrib_equal": "bold",
	"repr.attrib_value": "tan",
	"repr.brace": "bold gold1",
	"repr.comma": "bold",
	"repr.ellipsis": "light_yellow3",
	"repr.filename": "orchid",
	"repr.indent": "dim dark_sea_green",
	"repr.path": "orchid",
	"repr.tag_contents": "grey85",
	"repr.tag_end": "bold",
	"repr.tag_start": "bold",
	"repr.url": "not bold not italic underline cornflower_blue",
	"repr.uuid": "not bold light_yellow3",
	# Reglas
	"rule.line": "dark_sea_green",
	"rule.text": "none",
	# Status spinner
	"status.spinner": "dark_sea_green",
	# Tablas
	"table.caption": "dim italic",
	"table.cell": "none",
	"table.footer": "bold",
	"table.header": "bold",
	"table.title": "italic",
	# Tracebacks
	"traceback.border": "red3",
	"traceback.border.syntax_error": "red3",
	"traceback.exc_type": "bold red3",
	"traceback.exc_value": "none",
	"traceback.offset": "bold red3",
	"traceback.text": "none",
	"traceback.title": "bold red3",
	# Árbol
	"tree": "none",
	"tree.line": "none",
	# Redefinición de colores estándar de rich con los tonos de tu tema (usando nombres de rich)
	"black": "black",
	"red": "red3",
	"green": "green3",
	"yellow": "yellow3",
	"blue": "blue3",
	"magenta": "magenta3",
	"cyan": "cyan3",
	"white": "white",
	# Versiones "bright" ajustadas para usar nombres de rich
	"bright": "not dim",
	"bright_black": "grey35",
	"bright_red": "red1",
	"bright_green": "green1",
	"bright_yellow": "yellow1",
	"bright_blue": "blue1",
	"bright_magenta": "magenta1",
	"bright_cyan": "cyan1",
	"bright_white": "white",
})

# REWRITE BUILT-IN FUNCTIONS
con = Console(tab_size=2, theme=custom_theme)
rinput = con.input
rprint = con.print


# PATHS
CUR_DIR: Path = Path(__file__).cwd()
PDF_DIR: Path = CUR_DIR / "sample_notifications"
PDF_FILE: Path = PDF_DIR / "RES 04-04-2024 - DILIGENCIA PRELIMINAR.pdf"


class FileMetadata(BaseModel):
	"""Schema for file metadata.

	This `BaseModel` defines the structure for storing essential information about a file,
	including its name and full path, making it a clear and consistent data representation.

	Attributes:
	  name (str): The name of the file.
	  path (Path): The complete path to the file.
	"""

	name: str = Field(description="The name of the file.")
	path: Path = Field(description="The complete path to the file.")


class DocStatus(BaseModel):
	"""Schema for the outcome of a document processing task.

	This `BaseModel` encapsulates the result of parsing a single file.
	It provides a standardized structure that includes a status flag (`is_parsed`)
	to indicate if the text extraction was successful (i.e., not corrupt) and
	the resulting `Document` object containing the metadata and content.

	Attributes:
	  is_parsed (bool): The state of the parsing operation. `True` if the text extraction was successful (i.e., not corrupt), `False` otherwise.
	  document (Document): The langchain's `Document` object containing the metadata and content.
	"""

	is_parsed: bool = Field(
		description="The state of the parsing operation. `True` if the text extraction was successful (i.e., not corrupt), `False` otherwise."
	)
	document: Document = Field(description="The langchain's `Document` object containing the metadata and content.")


def find_files(dir_path: Path | str, file_type: str = "pdf") -> list[FileMetadata]:
	"""Searches and retrieves files from a specified directory.

	Args:
	  dir_path (Path | str): The target directory path to search for files.
	  file_type (str): The file extension to filter by (default: `"pdf"`).

	Returns:
	  list[FileMetadata]: A list of `FileMetadata` objects, where each object represents a file and contains its name and path.

	Raises:
	  ValueError: If the directory doesn't exist, is empty, or no files with the specified extension are found.
	"""

	dir_path = Path(dir_path)

	if not dir_path.is_dir():
		raise ValueError(f"❌ files_finder() => DIRECTORY ({dir_path}) DOESN'T EXIST.")

	if not any(dir_path.iterdir()):
		raise ValueError(f"❌ files_finder() => DIRECTORY ({dir_path}) IS EMPTY.")

	if not file_type.startswith("."):
		file_type = f".{file_type}"

	# SEARCH FOR REQUIRED FILES
	files_metadata: list[FileMetadata] = [
		FileMetadata(name=f.name, path=f)
		for f in track(
			dir_path.glob(f"*{file_type}"),
			description="[bold cyan]🔍 SEARCHING FILES[/]",
			total=len(list(dir_path.glob(f"*{file_type}"))),
		)
		if f.is_file()
	]

	# CHECK IF FILES WERE FOUND
	if not files_metadata:
		raise ValueError(f"❌ files_finder() => NO FILES OF TYPE ({file_type}) WERE FOUND IN DIRECTORY ({dir_path}).")

	return files_metadata


def clean_text(text: str) -> str:
	"""Cleans text by normalizing various whitespace characters and line breaks.

	This function performs several cleaning operations:
	  1. Replaces non-breaking space characters (`\\xa0`) with standard spaces.
	  2. Collapses multiple consecutive spaces into a single space.
	  3. Reduces sequences of three or more newline characters to just two newlines, ensuring consistent paragraph separation.
	  4. Trims leading and trailing whitespace from each segment separated by double newlines, and then from the entire cleaned text.

	The goal is to standardize the text format, making it more readable and suitable for further processing.

	Args:
	  text (str): The input text to be cleaned.

	Returns:
	  str: The cleaned text.
	"""

	# FROM NON-BREAKING SPACE CHARACTER TO A REGULAR SPACE
	text_without_non_breaking_spaces: str = re.sub(r"\xa0", " ", text)
	# FROM MULTIPLE SPACES TO A SINGLE SPACE
	text_without_multiple_spaces: str = re.sub(r" {2,}", " ", text_without_non_breaking_spaces)
	# FROM >=3 LINE BREAKS TO DOUBLE LINE BREAKS
	text_without_multiple_line_breaks: str = re.sub(r"\n{3,}", "\n\n", text_without_multiple_spaces)
	# TRIM LEADING AND TRAILING WHITESPACE
	text_without_leading_and_trailing_whitespace: str = "\n\n".join([
		double_line_break.strip() for double_line_break in text_without_multiple_line_breaks.split("\n\n")
	])

	text_cleaned: str = text_without_leading_and_trailing_whitespace.strip()

	return text_cleaned


def is_text_corrupt(text) -> bool:
	"""Verifies if the extracted text contains corrupt characters or is encoded incorrectly.

	This is determined by checking if the text is empty or if the ratio of alphabetic characters and spaces to total characters is below 0.7.

	Args:
	  text (str): The text to be checked for corruption.

	Returns:
	  bool: `True` if the text is considered corrupt, `False` otherwise.
	"""

	if not text.strip():
		return True

	# COUNTS ALPHABETIC CHARACTERS & SPACES
	total_chars: int = len(text)
	valid_chars: int = sum(c.isalpha() or c.isspace() for c in text)

	# IF TOO FEW ALPHABETIC CHARACTERS, MARK AS CORRUPT
	if (valid_chars / total_chars) < 0.7:
		return True

	return False


def select_llm(
	model: Literal[
		"gcomp",
		"gcomp_mini",
		"gpt20",
		"gpt120",
		"gmn20flash",
		"gmn25flash",
		"gmn25lite",
		"gmn3pro",
		"llama31",
		"llama33",
		"llama4guard",
		"llama4scout",
		"qwen",
	],
) -> Union[ChatGroq, ChatGoogleGenerativeAI]:
	"""Select the LLM to use.

	Args:
		model (Literal["gcomp", "gcomp_mini", "gpt20", "gpt120", "gmn20flash", "gmn25flash", "gmn25lite", "gmn3pro", "llama31", "llama33", "llama4guard", "llama4scout", "qwen"]): The desired LLM to use.

	Returns:
		Union[ChatGroq,ChatGoogleGenerativeAI]: An instance based on the selected model.

	Raises:
		AssertionError: If an invalid model is provided.
	"""

	# Mapeo de modelos
	models: dict[str, tuple[str, str]] = {
		# Groq models
		"gcomp": ("groq", "groq/compound"),
		"gcomp_mini": ("groq", "groq/compound-mini"),
		"gpt20": ("groq", "openai/gpt-oss-20b"),
		"gpt120": ("groq", "openai/gpt-oss-120b"),
		"llama31": ("groq", "llama-3.1-8b-instant"),
		"llama33": ("groq", "llama-3.3-70b-versatile"),
		"llama4guard": ("groq", "meta-llama/llama-guard-4-12b"),
		"llama4scout": ("groq", "meta-llama/llama-4-scout-17b-16e-instruct"),
		"qwen": ("groq", "qwen/qwen3-32b"),
		# Google models
		"gmn20flash": ("google", "gemini-2.0-flash"),
		"gmn25flash": ("google", "gemini-2.5-flash"),
		"gmn25lite": ("google", "gemini-2.5-flash-lite"),
		"gmn3pro": ("google", "gemini-3-pro-preview"),
	}

	wanted: str = cast(str, model).lower().strip()

	assert wanted in models, f"\033[1;31m❗INVALID LLM MODEL: {wanted}❗\033[0m"

	provider, model_name = models[wanted]
	temp = 0.0

	if provider == "groq":
		return ChatGroq(model=model_name, temperature=temp)
	return ChatGoogleGenerativeAI(model=model_name, temperature=temp)
