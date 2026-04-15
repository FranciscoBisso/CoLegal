"""Data schemas and states for court ruling processing.

This module defines the Pydantic structures used for structured information extraction and state management within the notification analysis subgraph.
"""

import datetime
from typing import Annotated, Literal

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from schemas.shared import GraphError, merge_lists, merge_tuples


# SCHEMAS
class DespachoJudicialBase(BaseModel):
  """Representación integral de un despacho judicial para extracción estructurada.

  Capta la estructura completa del despacho judicial, integrando tanto el texto que contiene la voluntad del órgano judicial como los datos que hacen a los requisitos formales para su validez legal.

  Attributes:
    caratula (str): Identificación de las partes y el objeto del proceso judicial (ej: "Sánchez c/ López s/ Daños").
    fecha_firma (datetime.datetime): Fecha y hora en que se registró la firma digital o física del documento.
    firmantes (list[str]): Nombres de los funcionarios judiciales que suscriben el documento.
    fuero (str): Fuero del juzgado o Sala interviniente (Civil, Comercial, Laboral, etc.).
    jurisdiccion (str): Ámbito territorial o institucional de competencia del juzgado o Sala interviniente (ej: Poder Judicial de la Nación, Poder Judicial de la Provincia de Buenos Aires, etc.).
    num_expediente (str): Número único de identificación del expediente judicial (ej: 12345/2023).
    num_juzgado (int): Número del juzgado o Sala interviniente.
    textual (str): Transcripción literal y completa de las declaraciones, órdenes, mandatos y decisiones del órgano judicial.
  """

  caratula: str = Field(
    description="Identificación de las partes y el objeto del proceso judicial (ej: 'Sánchez c/ López s/ Daños')."
  )
  fecha_firma: datetime.datetime = Field(description="Fecha y hora de la firma el documento.")
  firmantes: list[str] = Field(
    description="Nombres de los funcionarios judiciales que suscriben el documento."
  )
  fuero: str = Field(
    description="Fuero del juzgado o Sala interviniente (Civil, Comercial, Laboral, etc.)."
  )
  jurisdiccion: str = Field(
    description="Ámbito territorial o institucional de competencia del juzgado o Sala interviniente"
    " (ej: Poder Judicial de la Nación, Poder Judicial de la Provincia de Buenos Aires, etc.)."
  )
  num_expediente: str = Field(
    description="Número único de identificación del expediente judicial (ej: 12345/2023)."
  )
  num_juzgado: int = Field(
    description="Número del juzgado o Sala interviniente (extraer solo el número entero)."
  )
  textual: str = Field(
    description="Transcripción literal y completa de las declaraciones, órdenes, mandatos y decisiones del órgano judicial."
    " Omitir encabezados administrativos repetitivos o pies de página técnicos que no formen parte del sentido jurídico."
  )


class SilogismoJuridico(BaseModel):
  """Estructura silogística de una resolución judicial.

  Representa el razonamiento del juez a través de sus tres componentes fundamentales.

  Attributes:
    plataforma_juridica (str): La norma jurídica aplicable (leyes, jurisprudencia, doctrina, etc.).
    plataforma_factica (str): Los hechos del caso concreto y/o actos procesales bajo análisis.
    conclusion (str): La decisión (resolución) final del asunto.
  """

  plataforma_juridica: str = Field(
    description="La norma jurídica aplicable (leyes, jurisprudencia, doctrina, etc.) que sirve de fundamento."
  )
  plataforma_factica: str = Field(
    description="Los hechos del caso concreto y/o actos procesales que se analizan bajo la norma."
  )
  conclusion: str = Field(description="La decisión (resolución) final o mandato que se desprende.")


class ResolucionesExtraidas(BaseModel):
  """Esquema para la extracción de múltiples resoluciones silogísticas.

  Attributes:
    listado (list[SilogismoJuridico]): Lista de resoluciones estructuradas silogísticamente.
  """

  listado: list[SilogismoJuridico] = Field(
    description="Lista de resoluciones judiciales estructuradas según el silogismo judicial."
  )


class ResolucionClasificada(SilogismoJuridico):
  """Representación de una resolución judicial clasificada.

  Attributes:
    especie (Literal["Providencia simple", "Sentencia interlocutoria", "Sentencia homologatoria", "Sentencia definitiva"]): Especie de resolución judicial según el régimen procesal nacional.
  """

  especie: Literal[
    "Providencia simple",
    "Sentencia interlocutoria",
    "Sentencia homologatoria",
    "Sentencia definitiva",
  ]


class DespachoJudicialProcesado(DespachoJudicialBase):
  """Modelo consolidado de un despacho judicial tras su análisis completo.

  Hereda de `DespachoJudicialBase` y añade los campos: `metadatos` y `resoluciones`.

  Attributes:
    metadatos (dict): Metadatos del pdf.
    resoluciones (list[ResolucionClasificada]): Lista definitiva de las resoluciones detectadas y clasificadas en el despacho judicial.
  """

  metadatos: dict = Field(default_factory=dict, description="Metadatos del pdf.")
  resoluciones: list[ResolucionClasificada] = Field(
    description="Lista definitiva de las resoluciones detectadas y clasificadas en el despacho judicial."
  )


# STATES
class Doc2RulingsState(BaseModel):
  """Definition of the internal state for the `doc2rulings` subgraph.

  Manages the document context as it progresses from raw text to structured metadata and finally to isolated judicial resolutions.

  Attributes:
    classified_rulings (list[ResolucionClasificada] | None): A list of the identified court orders in a court ruling, managed via the `merge_lists` reducer. Default value is `None`.
    document (Document): The source document containing the text to be parsed.
    errors (tuple[GraphError, ...] | None): A tuple of errors managed via the `merge_tuples` reducer. Default value is `None`.
    extracted_rulings (list[SilogismoJuridico] | None): A list of the identified court orders in a court ruling. Default value is `None`.
    parsed_document (DespachoJudicialBase | None): The document parsed into its constituent parts: metadata & textual. Default value is `None`.
  """

  classified_rulings: Annotated[list[ResolucionClasificada] | None, merge_lists] = Field(
    default=None,
    description="A list of the identified court orders in a court ruling. Default value is `None`.",
  )
  document: Document = Field(
    description="The document that contains the text of the court rulings."
  )
  errors: Annotated[tuple[GraphError, ...] | None, merge_tuples] = Field(
    default=None,
    description="The collection of errors encountered during graph execution. Default value is `None`.",
  )
  extracted_rulings: list[SilogismoJuridico] | None = Field(
    default=None,
    description="A list of the identified court orders in a court ruling. Default value is `None`.",
  )
  parsed_document: DespachoJudicialBase | None = Field(
    default=None,
    description="The document parsed into its constituent parts: metadata & textual. Default value is `None`.",
  )
