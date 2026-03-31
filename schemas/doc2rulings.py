"""Data schemas and states for court ruling processing.

This module defines the Pydantic structures used for structured information
extraction and state management within the notification analysis subgraph.
"""

import datetime
from typing import Annotated

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from schemas.shared import GraphError, merge_tuples


# SCHEMAS
class MetadatosDespachoJudicial(BaseModel):
  """Metadatos identitarios de un despacho judicial.

  Contiene la información estructural y de contexto que permite identificar
  un expediente y la validez del documento emitido.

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
  """Representación integral de un despacho judicial.

  Este modelo se utiliza para realizar una extracción técnica de documentos judiciales.
  El objetivo es capturar de forma fidedigna tanto la identificación del expediente (metadatos) como la voluntad del juez (cuerpo).

  Attributes:
    cuerpo (str): El texto de la notificación que contiene las órdenes, mandatos o decisiones dictadas por el órgano judicial.
  """

  cuerpo: str = Field(
    description="Transcripción literal y completa del cuerpo textual del despacho judicial (documento) que contiene las órdenes, mandatos o decisiones dictadas por el órgano judicial."
    " Debe incluir todas las órdenes, mandatos o decisiones dictadas por el órgano judicial."
    " Omitir encabezados administrativos repetitivos o pies de página técnicos que no formen parte del sentido jurídico."
  )


class ResolucionesJudicialesExtraidas(BaseModel):
  """Colección de resoluciones judiciales extraídas del cuerpo de un despacho judicial.

  Attributes:
    listado (list[str]): Listado de resoluciones judiciales extraídas del cuerpo de un despacho judicial.
  """

  listado: list[str] = Field(
    description="Listado de resoluciones judiciales extraídas del cuerpo de un despacho judicial."
  )


class DespachoJudicialProcesado(DespachoJudicialBase):
  """Representación integral de un despacho judicial con sus resoluciones extraídas.

  Attributes:
    resoluciones_extraidas (list[str]): Listado de resoluciones judiciales extraídas del cuerpo de un despacho judicial.
  """

  resoluciones_extraidas: list[str] = Field(
    description="Listado de resoluciones judiciales extraídas del cuerpo de un despacho judicial."
  )


# STATES
class Doc2RulingsState(BaseModel):
  """Represents the internal state for the court ruling subgraph.

  Attributes:
    document (Document): Source document containing the text to be processed.
    errors (Annotated[tuple[GraphError, ...], merge_tuples]): The errors encountered during graph execution. Default value is `None`.
    extracted_rulings (list[str] | None): A list of extracted court rulings from the document. Default value is `None`.
    parsed_document (DespachoJudicialBase | None): The document parsed into its constituent parts: metadata & body. Default value is `None`.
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
