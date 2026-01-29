"""Data models and state definitions for the notification management system.

This module contains the Pydantic models used for state management in LangGraph,
data transfer between nodes (payloads), and the representation of judicial
notifications and resolutions. It also includes state reducer functions.
"""

import datetime
import operator
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from utils import DocStatus, FileMetadata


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
		dir_path (Path | str): The directory path where PDF files are located.
		parsed_docs (Annotated[list[DocStatus], operator.add]): A list of documents that have been successfully parsed.
		unparsed_docs (Annotated[list[DocStatus], reduce_unparsed_docs]): A list of documents that have not yet been successfully parsed.
	"""

	dir_path: Path | str = Field(description="The path to the directory containing the PDF files.")
	parsed_docs: Annotated[list[DocStatus], operator.add] = Field(
		default=[], description="The list of documents that were parsed successfully."
	)
	unparsed_docs: Annotated[list[DocStatus], reduce_unparsed_docs] = Field(
		default=[], description="The list of documents that were not parsed."
	)


class SendPdf2Parse(BaseModel):
	"""Represents the payload sent to parsing nodes.

	Attributes:
		pdf2parse (FileMetadata | DocStatus): The file metadata or document status object to be processed.
	"""

	pdf2parse: FileMetadata | DocStatus = Field(description="The document to parse.")


class ResolucionExtraida(BaseModel):
	"""Esta clase representa la estructura silogística propia de una resolución judicial.

	Attributes:
	  derecho (str | None): La normativa y/o la costumbre y/o la doctrina y/o la jurisprudencia invocada como sustento legal de la resolución judicial. Default: None
	  hechos (str | None): Los hechos aludidos como soporte fáctico de la resolución judicial. Default: None
	  decision (str): La conclusión arribada, ya sea un mandato que ordena o uno que simplemente declara
	"""

	derecho: str | None = Field(
		default=None,
		description="Opcional. La normativa y/o la costumbre y/o la doctrina y/o la jurisprudencia invocada como sustento legal de la resolución judicial. Default: None",
	)
	hechos: str | None = Field(
		default=None,
		description="Opcional. Los hechos aludidos como soporte fáctico de la resolución judicial. Default: None",
	)
	decision: str = Field(
		description="Obligatorio. Es la conclusión arribada, ya sea un mandato que ordena o uno que simplemente declara."
	)


class ResolucionClasificada(ResolucionExtraida):
	"""Representa una resolución judicial y su clasificación legal.

	Extiende la estructura silogística base (hechos, derecho, decisión) de `ResolucionExtraida`
	añadiendo una etiqueta que identifica la clase legal a la que pertenece la resolución.

	Attributes:
	  clase (Literal["Providencia simple", "Sentencia interlocutoria", "Sentencia homologatoria", "Sentencia definitiva"]): Clasificación legal de la resolución: 'Providencia simple', 'Sentencia interlocutoria', 'Sentencia homologatoria', 'Sentencia definitiva'.
	"""

	clase: Literal["Providencia simple", "Sentencia interlocutoria", "Sentencia homologatoria", "Sentencia definitiva"] = (
		Field(
			description="Clasificación legal de la resolución: 'Providencia simple', 'Sentencia interlocutoria', 'Sentencia homologatoria', 'Sentencia definitiva'.",
		)
	)


class NotificacionBase(BaseModel):
	"""Clase base con los campos comunes de una notificación judicial.

	Attributes:
	  caratula (str): La carátula del expediente, por ej: PÉREZ, JUAN C/ GÓMEZ, JACINTO S/DESALOJO.
	  competencia_material (str): La competencia del juzgado en función de la materia (Civil, Comercial, Contencioso Administrativo, etc).
	  fecha_firma (datetime.datetime): La fecha en que se firma la notificación.
	  firmante (str): El nombre del funcionario judicial que suscribe la notificación.
	  jurisdiccion (str): La competencia del juzgado en función del territorio (Poder Judicial de la Nación, Poder Judicial de la Provincia de Buenos Aires, Poder Judicial de la Ciudad Autónoma de Buenos Aires, etc).
	  num_expediente (str): El número de expediente judicial, por ejemplo: 1234/2023.
	  num_juzgado (int): El número del juzgado.
	"""

	caratula: str = Field(description="La carátula del expediente, por ej: PÉREZ, JUAN C/ GÓMEZ, JACINTO S/DESALOJO.")
	competencia_material: str = Field(
		description="La competencia del juzgado en función de la materia (Civil, Comercial, Contencioso Administrativo, etc)."
	)
	fecha_firma: datetime.datetime = Field(description="La fecha en que se firma la notificación.")
	firmante: str = Field(description="El nombre del funcionario judicial que suscribe la notificación.")
	jurisdiccion: str = Field(
		description="La competencia del juzgado en función del territorio (Poder Judicial de la Nación, Poder Judicial de la Provincia de Buenos Aires, Poder Judicial de la Ciudad Autónoma de Buenos Aires, etc)."
	)
	num_expediente: str = Field(description="El número de expediente judicial, por ejemplo: 1234/2023.")
	num_juzgado: int = Field(description="El número del juzgado.")


class NotificacionExtraida(NotificacionBase):
	"""Notificación judicial con resoluciones extraídas.

	Esta clase se utiliza en la fase de extracción, donde se identifican
	las resoluciones judiciales contenidas en la notificación.

	Attributes:
	  resoluciones_extraidas (list[ResolucionExtraida]): Lista de objetos `ResolucionExtraida`
	    que representan las decisiones judiciales contenidas en la notificación.
	"""

	resoluciones_extraidas: list[ResolucionExtraida] = Field(
		description="Lista de resoluciones judiciales extraídas de la notificación."
	)


class NotificacionClasificada(NotificacionBase):
	"""Notificación judicial con resoluciones clasificadas.

	Esta clase se utiliza en la fase de clasificación, donde las resoluciones
	ya extraídas se categorizan según su tipo legal.

	Attributes:
	  resoluciones_clasificadas (list[ResolucionClasificada]): Lista de objetos `ResolucionClasificada`
	    que representan las decisiones judiciales clasificadas contenidas en la notificación.
	"""

	resoluciones_clasificadas: list[ResolucionClasificada] = Field(
		description="Lista de resoluciones judiciales clasificadas de la notificación."
	)


class NotificacionState(BaseModel):
	"""Represents the state of the notifications manager graph.

	Attributes:
		classified_resolutions (Annotated[list[NotificacionClasificada], operator.add]): A list of classified notifications.
		extracted_resolutions (Annotated[list[NotificacionExtraida], operator.add]): A list of extracted notifications.
		parsed_docs (Annotated[list[DocStatus], operator.add]): A list of documents that have been successfully parsed.
	"""

	classified_resolutions: Annotated[list[NotificacionClasificada], operator.add] = []
	extracted_resolutions: Annotated[list[NotificacionExtraida], operator.add] = []
	parsed_docs: Annotated[list[DocStatus], operator.add] = []


class SendNotification(BaseModel):
	"""Represents the payload sent to the extractor nodes.

	Attributes:
		notification (DocStatus | NotificacionExtraida): The document status object (DocStatus) or the notification object (NotificacionExtraida) to be processed.
	"""

	notification: DocStatus | NotificacionExtraida


class GraphState(PDFLoaderState, NotificacionState):
	"""Represents the unified state of the orchestrator workflow.

	This class centralizes the state required to coordinate PDF parsing and subsequent
	notification management. By inheriting from both `PDFLoaderState` and
	`NotificacionState`, it enables the orchestrator graph to maintain full
	traceability of documents, from initial loading to final legal classification.

	Attributes:
		classified_resolutions (list[NotificacionClasificada]): List of notifications whose
			resolutions have been classified according to their legal category.
		dir_path (Path | str): The directory path containing the PDF files to be processed.
		extracted_resolutions (list[NotificacionExtraida]): List of notifications with their
			respective judicial resolutions extracted.
		parsed_docs (list[DocStatus]): Accumulator for documents that have been successfully
			transformed into text/markdown.
		unparsed_docs (list[DocStatus]): List of documents that failed the parsing process
			 or integrity validation.
	"""
