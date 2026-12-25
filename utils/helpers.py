"""Utilities (functions & constants) for graphs' workflows."""

import re
from pathlib import Path
from traceback import FrameSummary, StackSummary, extract_tb
from typing import Annotated, Literal, LiteralString

from langchain_core.runnables import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langgraph.types import Command, N
from pydantic import BaseModel, ConfigDict, Field
from rich.progress import track

from config import LLMSettings, get_llm_settings
from schemas.shared import FileMetadata, GraphError

type LLMProvider = Literal[
  # Groq — OpenAI-compatible models
  "gpt20",
  "gpt120",
  # Groq — Qwen-compatible models
  "qwen3",
  # Google — Gemini 2.5
  "gmn25flash",
  "gmn25lite",
  "gmn25pro",
  # Google — Gemini 3
  "gmn3",
  # 3.1.
  "gmn31lite",
  "gmn31pro",
  # 3.5.
  "gmn35flash",
  "gmn35lite",
  # 3.6.
  "gmn36flash",
  # 3.7.
  "gmn37flash",
  # 3.8.
  "gmn38flash",
  # Google — Gemini 4
  "gmn4argon",
  "gmn4carbon",
  "gmn4hydrogen",
]


class ModelDefinition(BaseModel):
  """Provider and remote model name for a local model identifier.

  Attributes:
    provider (``Literal["groq", "google"]``): The LLM provider.
    model_name (``str``): The remote model name.
  """

  model_config = ConfigDict(extra="forbid", validate_assignment=True, str_strip_whitespace=True)
  provider: Literal["groq", "google"]
  model_name: str


MODELS: dict[LLMProvider, ModelDefinition] = {
  # Groq — OpenAI-compatible models
  "gpt20": ModelDefinition(provider="groq", model_name="openai/gpt-oss-20b"),
  "gpt120": ModelDefinition(provider="groq", model_name="openai/gpt-oss-120b"),
  # Groq — Qwen and MiniMax
  # ---
  "qwen3": ModelDefinition(provider="groq", model_name="qwen/qwen3.8-27b"),
  # Google — Gemini 2.5
  "gmn25flash": ModelDefinition(provider="google", model_name="gemini-2.5-flash"),
  "gmn25lite": ModelDefinition(provider="google", model_name="gemini-2.5-flash-lite"),
  "gmn25pro": ModelDefinition(provider="google", model_name="gemini-2.5-pro"),
  # Google — Gemini 3
  "gmn3": ModelDefinition(provider="google", model_name="gemini-3-flash-preview"),
  # 3.1.
  "gmn31lite": ModelDefinition(provider="google", model_name="gemini-3.1-flash-lite"),
  "gmn31pro": ModelDefinition(provider="google", model_name="gemini-3.1-pro-preview"),
  # 3.5.
  "gmn35flash": ModelDefinition(provider="google", model_name="gemini-3.5-flash"),
  "gmn35lite": ModelDefinition(provider="google", model_name="gemini-3.5-flash-lite"),
  # 3.6.
  "gmn36flash": ModelDefinition(provider="google", model_name="gemini-3.6-flash"),
  # 3.7.
  "gmn37flash": ModelDefinition(provider="google", model_name="gemini-3.7-flash"),
  # 3.8.
  "gmn38flash": ModelDefinition(provider="google", model_name="gemini-3.8-flash"),
  # Google — Gemini 4
  "gmn4argon": ModelDefinition(provider="google", model_name="gemini-4-argon"),
  "gmn4carbon": ModelDefinition(provider="google", model_name="gemini-4-carbon"),
  "gmn4hydrogen": ModelDefinition(provider="google", model_name="gemini-4-hydrogen"),
}

Temp = Annotated[float, Field(default=0.0, ge=0.0, le=1.0, description="LLM sampling temperature.")]


# PATHS
CWD: Path = Path(__file__).cwd()
PDF_DIR: Path = CWD / "pdf"
PDF_FILE: Path = PDF_DIR / "RES 04-04-2024 - DILIGENCIA PRELIMINAR.pdf"


settings: LLMSettings = get_llm_settings()


# UTILITY FUNCTIONS
def find_files(dir_path: Path | str, file_type: str = "pdf") -> list[FileMetadata]:
  """Searches for files of a specific type in a directory.

  Args:
    dir_path (Path | str): The directory path to search.
    file_type (str): The file extension to filter by. Defaults to `"pdf"`.

  Returns:
    A list of `FileMetadata` objects for found files.

  Raises:
    ValueError: If the directory does not exist, is empty, or no files of the specified type are found.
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
    raise FileNotFoundError(f"❌ files_finder() => NO FILES OF TYPE ({file_type}) WERE FOUND IN DIRECTORY ({dir_path}).")

  return files_metadata


def clean_text(text: str) -> str:
  """Normalizes whitespace and line breaks in text.

  Performs the following operations:
    1. Replaces non-breaking spaces with standard spaces.
    2. Collapses multiple spaces into single spaces.
    3. Normalizes multiple line breaks (3+) to double line breaks.
    4. Trims leading/trailing whitespace from paragraphs.

  Args:
    text (str): The input text to clean.

  Returns:
    The cleaned and normalized text.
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


def is_text_corrupt(text: str) -> bool:
  """Checks if text appears to be corrupt or malformed.

  Determines corruption based on the ratio of valid characters (alphabetic and spaces) to total characters.

  Args:
    text (str): The text to analyze.

  Returns:
    `True` if the text is empty or has a low valid character ratio (< 0.7), `False` otherwise.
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


def validate_content(text: str, keywords: list[str]) -> bool:
  """Validates if the extracted text is sufficient and contains relevant keywords.

  Args:
    text: The extracted text to validate.
    keywords: List of keywords to search for (case-insensitive)

  Returns:
    `True` if text is not corrupt and contains at least one keyword.
  """
  if not text or is_text_corrupt(text):
    return False

  lowered_txt: str = text.lower()
  return any(word.lower() in lowered_txt for word in keywords)


def load_md_file(path2md: Path) -> str:
  """Loads a markdown file using `pathlib.Path`.

  Args:
    path2md (Path): The path to the markdown file.

  Returns:
    The content of the markdown file.
  """

  return path2md.read_text(encoding="utf-8")


def select_llm(model: LLMProvider, temp: Temp = 0.0, *, settings: LLMSettings | None = None) -> ChatGroq | ChatGoogleGenerativeAI:
  """Instantiate a chat model from the local model registry.

  Args:
    model (``LLMProvider``): Local identifier of the model to instantiate:
      *gpt20*, *gpt120*, *qwen3*, *gmn25flash*, *gmn25lite*, *gmn25pro*,
      *gmn3*, *gmn31lite*, *gmn31pro*, *gmn35flash*, *gmn35lite*, *gmn36flash*,
      *gmn37flash*, *gmn38flash*, *gmn4argon*, *gmn4carbon*, *gmn4hydrogen*.
    temp (``Temp``): Sampling temperature, between ``0.0`` and ``1.0``.
      Defaults to ``0.0`` (deterministic). Higher values increase randomness.
    settings (``LLMSettings | None``): Optional settings instance.
      If omitted, cached settings are loaded automatically. Defaults to ``None``.

  Returns:
    An initialized ``ChatGroq`` or ``ChatGoogleGenerativeAI`` instance.

  Raises:
    ValueError: If the model is unsupported, the temperature is invalid,
      or the selected provider's API key is missing.
  """
  try:
    definition: ModelDefinition = MODELS[model]
  except KeyError as exc:
    supported: LiteralString = ", ".join(MODELS)
    error_msg: str = f"Model not supported: {model!r}. Models available: {supported}."
    raise ValueError(error_msg) from exc

  config: LLMSettings = settings if settings is not None else get_llm_settings()
  provider: Literal["google", "groq"] = definition.provider
  model_name: str = definition.model_name

  if provider == "groq":
    api_key: str = config.require_groq_api_key()
    return ChatGroq(api_key=api_key, model=model_name, temperature=temp)

  api_key = config.require_google_api_key()
  return ChatGoogleGenerativeAI(api_key=api_key, model=model_name, temperature=temp)


def traceback2str(error: Exception) -> str | None:
  """Extracts a concise, single-frame string representation of an exception's traceback.

  Args:
    error (`Exception`): The exception object to process.

  Returns:
    A formatted string `filename > line > code` or `None` if no traceback exists.
  """
  if not error.__traceback__:
    return None

  tb_frames: StackSummary = extract_tb(error.__traceback__, limit=1)
  tb_frame: FrameSummary = tb_frames[0]

  return f"{Path(tb_frame.filename).name} > {tb_frame.lineno} > {tb_frame.line}"


def dispatch_error(config: RunnableConfig, error: Exception, goto: str | None = None, graph: str | None = None) -> Command[N]:
  """Creates a LangGraph `Command` to report a standardized error with forensic context.

  This utility centralizes error reporting across the system,
  ensuring that all failures are captured with consistent metadata (tracebacks, originating node)
  for later forensic analysis.
  It returns a `Command` object that updates the 'errors' key in the graph state
  and orchestrates the transition to a fallback or terminal node.

  Args:
    config (`RunnableConfig`): Configuration for a `Runnable`.
    error (`Exception`): The exception object to report.
    goto (`str | None`): Can be one of the following:
      - Name of the node to navigate to next (any node that belongs to the specified `graph`)
      - Sequence of node names to navigate to next
      - `Send` object (to execute a node with the input provided)
      - Sequence of `Send` objects
    graph (`str | None`): Graph to send the command to: `None`, the current graph;
      `Command.PARENT`, closest parent graph.

  Returns:
    A `Command` configured to update the state with a new `GraphError`
    and navigate to the specified `goto` node.

  Raises:
    KeyError: If `config` does not contain a `metadata` dictionary.
    ValueError: If `error` is not a valid `Exception` object.
  """
  if not config.get("metadata"):
    msg = "❌ Missing `config['metadata']`."
    raise KeyError(msg)
  if not error or not isinstance(error, Exception):
    msg_0 = "❌ `error` must be a valid `Exception` object."
    raise ValueError(msg_0)

  parent_graph: Literal["__parent__"] | None = Command.PARENT if graph else None
  at_node: str = config["metadata"].get("langgraph_node", "unknown")
  exc_type: str = type(error).__name__
  msg: str = str(error)
  tb: str | None = traceback2str(error)
  thread_id: str = config["metadata"].get("thread_id", "unknown")

  return Command(
    graph=parent_graph,
    goto=goto,
    update={
      "errors": (GraphError(node=at_node, error_msg=msg, exception_type=exc_type, traceback=tb, thread_id=thread_id),),
    },
  )
