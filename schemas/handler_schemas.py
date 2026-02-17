"""Data models and state definitions for the notification management system.

This module contains the Pydantic models used for state management in LangGraph,
data transfer between nodes (payloads), and the representation of judicial
notifications and resolutions. It also includes state reducer functions.
"""

import datetime
import operator
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from utils import DocStatus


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


# SCHEMAS
class MetadatosNotificacionJudicial(BaseModel):
  """Representa el conjunto de metadatos identificatorios de una notificación judicial.

  Esta clase contiene la información estructural y de contexto que permite identificar
  el expediente, el juzgado interviniente y la validez temporal del documento.

  Attributes:
    caratula (str): Identificación de las partes y el objeto del juicio (ej: "Sánchez c/ López s/ Daños").
    competencia_material (str): Fuero o materia en la que interviene el juzgado (Civil, Laboral, etc.).
    fecha_firma (datetime.datetime): Fecha y hora en que se registró la firma digital o física del documento.
    firmante (str): Nombre y cargo del funcionario judicial que suscribe la notificación.
    jurisdiccion (str): Ámbito territorial o institucional del juzgado (ej: PJN, PBA, CABA).
    num_expediente (str): Código alfanumérico único de identificación del proceso judicial.
    num_juzgado (int): Identificador numérico de la unidad judicial emisora.
  """

  caratula: str = Field(description="Identificación de las partes y el tipo de proceso (carátula).")
  competencia_material: str = Field(description="Materia o fuero del juzgado interviniente (Civil, Comercial, etc.).")
  fecha_firma: datetime.datetime = Field(description="Fecha y hora de la firma del documento.")
  firmante: str = Field(description="Funcionario judicial que suscribe el acto.")
  jurisdiccion: str = Field(description="Ámbito territorial o institucional de competencia (ej: PJN, PBA).")
  num_expediente: str = Field(description="Número único de identificación del expediente judicial.")
  num_juzgado: int = Field(description="Número identificatorio del juzgado.")


class NotificacionJudicialBase(MetadatosNotificacionJudicial):
  """Modelo base que integra los metadatos y el contenido de una notificación judicial.

  Extiende `MetadatosNotificacionJudicial` añadiendo el cuerpo textual del documento,
  donde reside la parte dispositiva de la decisión judicial.

  Attributes:
    cuerpo (str): El texto de la notificación que contiene las órdenes, mandatos
      o decisiones dictadas por el órgano judicial.
  """

  cuerpo: str = Field(
    description="El cuerpo textual de la notificación (documento) que contiene las órdenes, mandatos o decisiones dictadas por el órgano judicial."
  )


class ResolucionBase(BaseModel):
  """Esta clase representa la estructura silogística (tripartita) propia de una resolución judicial.

  Attributes:
    decision (str): La conclusión arribada, ya sea un mandato que ordena o uno que simplemente declara
    derecho (str | None): La normativa y/o la costumbre y/o la doctrina y/o la jurisprudencia invocada como sustento legal de la resolución judicial. Default: None
    hechos (str | None): Los hechos aludidos como soporte fáctico de la resolución judicial. Default: None
  """

  decision: str = Field(
    description="Obligatorio. Es la conclusión arribada, ya sea un mandato que ordena o uno que simplemente declara."
  )
  derecho: str | None = Field(
    default=None,
    description="Opcional. La normativa y/o la costumbre y/o la doctrina y/o la jurisprudencia invocada como sustento legal de la resolución judicial. Default: None",
  )
  hechos: str | None = Field(
    default=None,
    description="Opcional. Los hechos aludidos como soporte fáctico de la resolución judicial. Default: None",
  )


class ResolucionCategorizada(ResolucionBase):
  """Representa una resolución judicial y su clasificación legal.

  Extiende la estructura silogística base (hechos, derecho, decisión) de `ResolucionBase`
  añadiendo una etiqueta que identifica la clase legal a la que pertenece la resolución.

  Attributes:
    clase (Literal["Providencia simple", "Sentencia interlocutoria", "Sentencia homologatoria", "Sentencia definitiva"]): Clasificación legal de la resolución: 'Providencia simple', 'Sentencia interlocutoria', 'Sentencia homologatoria', 'Sentencia definitiva'.
  """

  clase: Literal["Providencia simple", "Sentencia interlocutoria", "Sentencia homologatoria", "Sentencia definitiva"] = (
    Field(
      description="Clasificación legal de la resolución: 'Providencia simple', 'Sentencia interlocutoria', 'Sentencia homologatoria', 'Sentencia definitiva'.",
    )
  )


class ResolucionesExtraidas(BaseModel):
  """Conjunto de resoluciones identificadas en una notificación judicial.

  Attributes:
    contenido (list[ResolucionBase]): El conjunto de resoluciones judiciales identificadas.
  """

  contenido: list[ResolucionBase] = Field(description="El conjunto de resoluciones judiciales identificadas.")


class ResolucionesClasificadas(BaseModel):
  """Conjunto de resoluciones identificadas en una notificación judicial.

  Attributes:
    contenido (list[ResolucionCategorizada]): El conjunto de resoluciones judiciales identificadas y clasificadas.
  """

  contenido: list[ResolucionCategorizada] = Field(
    description="El conjunto de resoluciones judiciales identificadas y clasificadas."
  )


class ParsedJudicialNotification(MetadatosNotificacionJudicial):
  """Representa una notificación judicial parseada."""

  resoluciones: list[ResolucionCategorizada] = Field(description="Una lista de resoluciones judiciales.")


class JudicialNotificationState(BaseModel):
  """Represents the state of the notifications manager graph.

  Attributes:
          classified_resolutions (Annotated[list[NotificacionJudicialClasificada], operator.add]): A list of classified notifications.
          extracted_resolutions (Annotated[list[NotificacionJudicialExtraida], operator.add]): A list of extracted notifications.
          parsed_docs (Annotated[list[DocStatus], operator.add]): A list of documents that have been successfully parsed.
  """

  classified_resolutions: Annotated[list[ResolucionCategorizada], operator.add] = []
  extracted_resolutions: Annotated[list[ResolucionBase], operator.add] = []
  parsed_judicial_notifications: Annotated[list[ParsedJudicialNotification], operator.add] = []
  raw_judicial_notifications: list[DocStatus]


class SendNotification(BaseModel):
  """Represents the payload sent to the extractor nodes.

  Attributes:
          notification (DocStatus | NotificacionJudicialExtraida): The document status object (DocStatus) or the notification object (NotificacionJudicialExtraida) to be processed.
  """

  notification: DocStatus | NotificacionJudicialExtraida
