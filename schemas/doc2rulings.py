"""Data schemas and states for court ruling processing.

This module defines the Pydantic structures used for structured information extraction and state management within the notification analysis subgraph.
"""

import datetime
from typing import Annotated

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from schemas.shared import GraphError, merge_tuples


# SCHEMAS
class MetadatosDespachoJudicial(BaseModel):
  """Metadatos identitarios de un despacho judicial.

  Consolida la información técnica y de contexto que permite la correcta identificación del expediente y la validez legal del documento.

  Attributes:
    caratula (str): Identificación de las partes y el objeto del juicio (ej: "Sánchez c/ López s/ Daños").
    competencia_material (str): Fuero o materia en la que interviene el juzgado (Civil, Comercial, Laboral, etc.).
    fecha_firma (datetime.datetime): Fecha y hora en que se registró la firma digital o física del documento.
    firmante (str): Nombre y cargo del funcionario judicial que suscribe la notificación.
    jurisdiccion (str): Ámbito territorial o institucional del juzgado (ej: PJN, PBA, CABA).
    num_expediente (str): ID único de identificación del proceso judicial.
    num_juzgado (int): Identificador numérico de la unidad judicial emisora.
  """

  caratula: str = Field(description="Identificación de las partes y el tipo de proceso (carátula).")
  competencia_material: str = Field(
    description="Materia o fuero del juzgado interviniente (Civil, Comercial, Laboral, etc.)."
  )
  fecha_firma: datetime.datetime = Field(description="Fecha y hora de la firma del documento.")
  firmante: str = Field(description="Funcionario judicial que suscribe el acto.")
  jurisdiccion: str = Field(
    description="Ámbito territorial o institucional de competencia (ej: PJN, PBA)."
  )
  num_expediente: str = Field(
    description="Número único de identificación del expediente judicial (ej: 12345/2023)."
  )
  num_juzgado: int = Field(
    description="Número identificatorio del juzgado (extraer solo el número entero)."
  )


class DespachoJudicialBase(MetadatosDespachoJudicial):
  """Representación integral de un despacho judicial para extracción estructurada.

  Capta la estructura completa del documento, integrando tanto los metadatos del expediente como el cuerpo textual donde reside la voluntad del juez.

  Attributes:
    cuerpo (str): Transcripción literal de las órdenes, mandatos y decisiones del órgano judicial.
  """

  cuerpo: str = Field(
    description="Transcripción literal y completa del cuerpo textual del despacho judicial (documento) que contiene las órdenes, mandatos o decisiones dictadas por el órgano judicial."
    " Debe incluir todas las órdenes, mandatos o decisiones dictadas por el órgano judicial."
    " Omitir encabezados administrativos repetitivos o pies de página técnicos que no formen parte del sentido jurídico."
  )


class ResolucionesJudicialesExtraidas(BaseModel):
  """Esquema para la extracción de múltiples resoluciones desde un cuerpo textual.

  Attributes:
    listado (list[str]): Lista de resoluciones judiciales aisladas como cadenas de texto individuales.
  """

  listado: list[str] = Field(
    description="Lista de resoluciones judiciales extraídas del cuerpo de un despacho judicial."
  )


class DespachoJudicialProcesado(DespachoJudicialBase):
  """Modelo consolidado de un despacho judicial tras su análisis completo.

  Representa el fin del procesamiento de un documento, vinculando los metadatos judiciales con sus resoluciones ya identificadas y extraídas.

  Attributes:
    resoluciones_extraidas (list[str]): Lista definitiva de las resoluciones detectadas en el despacho judicial.
  """

  resoluciones_extraidas: list[str] = Field(
    description="Lista definitiva de las resoluciones detectadas en el despacho judicial."
  )


# STATES
class Doc2RulingsState(BaseModel):
  """Definition of the internal state for the `doc2rulings` subgraph.

  Manages the document context as it progresses from raw text to structured metadata and finally to isolated judicial resolutions.

  Attributes:
    document (Document): The source document containing the text to be parsed.
    errors (tuple[GraphError, ...] | None): A tuple of errors managed via the `merge_tuples` reducer.
    extracted_rulings (list[str] | None): A list of the latest identified resolution strings.
    parsed_document (DespachoJudicialBase | None): The judicial finding structured into its core parts (metadata and body).
  """

  document: Document = Field(
    description="The document that contains the text of the court rulings."
  )
  errors: Annotated[tuple[GraphError, ...] | None, merge_tuples] = Field(
    default=None,
    description="The collection of errors encountered during graph execution. Default value is `None`.",
  )
  extracted_rulings: list[str] | None = Field(
    default=None,
    description="A list of extracted court rulings from the document. Default value is `None`.",
  )
  parsed_document: DespachoJudicialBase | None = Field(
    default=None,
    description="The document parsed into its constituent parts: metadata & body. Default value is `None`.",
  )
