"""Data schemas and states for court ruling processing.

This module defines the Pydantic structures used for structured information
extraction and state management within the notification analysis subgraph.
"""

import datetime
from typing import Annotated

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from schemas.common import GraphErrors, merge_tuples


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


# STATES
class Doc2RulingsState(BaseModel):
  """Represents the internal state for the court ruling subgraph.

  Attributes:
    court_resolutions (EstructuraDespachoJudicial | None): The extracted court resolutions. Default is `None`.
    document (Document): Source document containing the text to be processed.
    errors (Annotated[tuple[GraphErrors, ...], operator.add]): The errors encountered during graph execution.
    parsed_court_rulings (EstructuraDespachoJudicial | None): The resulting structured extraction of court rulings. Default is `None`.
  """

  court_resolutions: DespachoJudicialBase | None = Field(
    default=None, description="The extracted court resolutions. Default value is `None`."
  )
  document: Document = Field(
    description="The document that contains the text of the court rulings."
  )
  errors: Annotated[tuple[GraphErrors, ...] | None, merge_tuples] = Field(
    default=None, description="The collection of errors encountered during graph execution."
  )
  parsed_court_rulings: DespachoJudicialBase | None = Field(
    default=None, description="The parsed court rulings. Default value is `None`."
  )
