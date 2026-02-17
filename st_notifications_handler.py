"""LangGraph workflow for extracting and classifying judicial resolutions.

This module defines the orchestration logic for identifying individual resolutions within legal notifications
and classifying them into their respective legal categories according to the Código Procesal Civil de la Nación [Argentina] (e.g., Providencia simple, Sentencia interlocutoria).
"""

from pathlib import PosixPath
from typing import Literal
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send, StateSnapshot

from schemas.handler_schemas import (
  JudicialNotificationState,
  NotificacionJudicialClasificada,
  NotificacionJudicialExtraida,
  SendNotification,
)
from utils import ChatGoogleGenerativeAI, ChatGroq, DocStatus, rprint, select_llm

load_dotenv()


llm4extraction: ChatGoogleGenerativeAI | ChatGroq = select_llm(model="gpt120")
llm4classification: ChatGoogleGenerativeAI | ChatGroq = select_llm(model="gmn25flash")


# NODES
def parallelize_structural_parsing(state: JudicialNotificationState) -> list[Send]:
  """Generates parallel resolution's extraction tasks for all notifications.

  Creates a `Send` object for each notification to be processed by the `get_resolutions_from_notification` node.

  Args:
          state: The current state of the notifications manager graph.

  Returns:
          A list of `Send` objects, each triggering a resolution's extraction task.
  """
  if state.parsed_docs is None:
    raise ValueError("No parsed documents found.")

  return [Send("structurally_parse_judicial_notification", SendNotification(notification=n)) for n in state.parsed_docs]


def structurally_parse_judicial_notification(state: SendNotification):
  """Extracts resolutions from a notification using trustcall's extractor.

  Args:
          state: The input state containing the notification to process.

  Returns:
          A dictionary containing a `NotificacionJudicialExtraida` object.
  """

  assert isinstance(state.notification, DocStatus)
  extraction_prompt: list[AnyMessage] = [
    SystemMessage(""),
    HumanMessage(f"\n\n<notificacion>\n{state.notification.content}\n</notificacion>"),
  ]

  extractor = llm4extraction.with_structured_output(NotificacionJudicialExtraida)
  extractor_output = extractor.invoke(extraction_prompt)

  assert isinstance(extractor_output, NotificacionJudicialExtraida)

  res: list[NotificacionJudicialExtraida] = [extractor_output]

  return {"parsed_notifications": res}


def parallelize_extraction(state: JudicialNotificationState) -> list[Send]:
  """Generates parallel resolution's extraction tasks for all notifications.

  Creates a `Send` object for each notification to be processed by the `get_resolutions_from_notification` node.

  Args:
          state: The current state of the notifications manager graph.

  Returns:
          A list of `Send` objects, each triggering a resolution's extraction task.
  """
  assert state.parsed_docs is not None
  return [Send("get_resolutions_from_notification", SendNotification(notification=n)) for n in state.parsed_docs]


def get_resolutions_from_notification(
  state: SendNotification,
) -> dict[Literal["extracted_resolutions"], list[NotificacionJudicialExtraida]]:
  """Extracts resolutions from a notification using trustcall's extractor.

  Args:
          state: The input state containing the notification to process.

  Returns:
          A dictionary containing a `NotificacionExtraida` object.
  """

  assert isinstance(state.notification, DocStatus)
  extraction_prompt: list[AnyMessage] = [
    SystemMessage(""),
    HumanMessage(f"\n\n<notificacion>\n{state.notification.content}\n</notificacion>"),
  ]

  extractor = llm4extraction.with_structured_output(NotificacionJudicialExtraida)
  extractor_output = extractor.invoke(extraction_prompt)

  assert isinstance(extractor_output, NotificacionJudicialExtraida)

  res: list[NotificacionJudicialExtraida] = [extractor_output]

  return {"extracted_resolutions": res}


def parallelize_classification(state: JudicialNotificationState) -> list[Send]:
  """Generates parallel resolution's classification tasks for all notifications.

  Creates a `Send` object for each notification to be processed by the `classify_resolutions` node.

  Args:
          state: The current state of the notifications manager graph.

  Returns:
          A list of `Send` objects, each triggering a resolution's extraction task.
  """
  return [Send("classify_resolutions", SendNotification(notification=n)) for n in state.extracted_resolutions]


def classify_resolutions(
  state: SendNotification,
) -> dict[Literal["classified_resolutions"], list[NotificacionJudicialClasificada]]:
  """Classifies resolutions from a notification using trustcall's extractor.

  Args:
          state: The input state containing the notification to process.

  Returns:
          A dictionary containing a `NotificacionJudicialClasificada` object.
  """

  assert isinstance(state.notification, NotificacionJudicialExtraida)
  classification_prompt: list[AnyMessage] = [
    SystemMessage(""),
    HumanMessage(f"\n\n<notificacion>\n```py\n{state.notification}\n```\n</notificacion>"),
  ]

  extractor = llm4classification.with_structured_output(NotificacionJudicialClasificada)

  extractor_output = extractor.invoke(classification_prompt)

  assert isinstance(extractor_output, NotificacionJudicialClasificada)

  res: list[NotificacionJudicialClasificada] = [extractor_output]

  return {"classified_resolutions": res}


# COMPILE GRAPH
def build_manager_graph() -> CompiledStateGraph:
  """Constructs and compiles the state graph for managing notifications.

  Defines the nodes and edges (conditional routing) of the LangGraph workflow.

  Returns:
          The compiled graph (`CompiledStateGraph`) ready for execution.
  """
  graph: StateGraph = StateGraph(JudicialNotificationState)
  # Nodes
  graph.add_node(get_resolutions_from_notification)
  graph.add_node(classify_resolutions)

  # Edges
  graph.add_conditional_edges(source=START, path=parallelize_extraction, path_map=["get_resolutions_from_notification"])
  graph.add_conditional_edges(
    source="get_resolutions_from_notification", path=parallelize_classification, path_map=["classify_resolutions"]
  )
  graph.add_edge("classify_resolutions", END)
  # Compile
  return graph.compile(checkpointer=MemorySaver(), name="notifications_manager_graph")


if __name__ == "__main__":
  graph: CompiledStateGraph = build_manager_graph()
  uploaded_docs: list[DocStatus] = [
    DocStatus(
      content="Signature Not Verified Digitally signed by MARIA DI FILIPPO Date: 2024.06.11 13:06:18 ART \n\n**==> picture [37 x 57] intentionally omitted <==**\n\nPoder Judicial de la Nación \n\n# JUZGADO CIVIL 58 \n\n1950/2024 \n\nPROVINCIA ART SA c/ INTEGRITY SEGUROS ARGENTINA S.A s/DILIGENCIAS PRELIMINARES \n\nBuenos Aires, de  junio de 2024.- IGM \n\nConcédese en relación el recurso de  apelación interpuesto contra el  pronunciamiento de fs. 16. \n\nOportunamente, de estar en condiciones,  elévense los autos al Tribunal de Alzada, en la forma  de estilo. \n\n#38617791#415584608#20240611104415348 \n\n",
      metadata={
        "format": "PDF 1.7",
        "title": "Despacho CIV 1950/2024 - SE CONCEDE RECURSO EN RELACION",
        "author": "",
        "subject": "",
        "keywords": "",
        "creator": "",
        "producer": "openhtmltopdf.com; modified using iText 2.1.7 by 1T3XT",
        "creationDate": "D:20240611130618-03'00'",
        "modDate": "D:20240611130618-03'00'",
        "trapped": "",
        "encryption": None,
        "path": PosixPath("/content/sample_data/RES 11-06-2024 -  SE CONCEDE RECURSO EN RELACION.pdf"),
      },
      is_parsed=True,
    ),
    DocStatus(
      content="Signature Not Verified Digitally signed by NATACHA GUASTELLA Date: 2024.02.02 20:41:43 ART \n\n**==> picture [37 x 57] intentionally omitted <==**\n\n## JUZGADO CIVIL 58 \n\n1950/2024 \n\nPROVINCIA ART SA c/ INTEGRITY SEGUROS ARGENTINA S.A s/DILIGENCIAS PRELIMINARES \n\nBuenos Aires,     de  febrero de 2024.- IGM\n\nPrevio a proveer lo que en derecho corresponda, cumpla el profesional interviniente con lo  dispuesto por el art. 51, inc. d) de la ley 23.187. \n\n#38617791#398498421#20240202100404657 \n\n",
      metadata={
        "format": "PDF 1.7",
        "title": "Despacho CIV 1950/2024 - BONO DERECHO FIJO. ORDEN DE ACOMPAÑARLO",
        "author": "",
        "subject": "",
        "keywords": "",
        "creator": "",
        "producer": "openhtmltopdf.com; modified using iText 2.1.7 by 1T3XT",
        "creationDate": "D:20240202175809-03'00'",
        "modDate": "D:20240202204143-03'00'",
        "trapped": "",
        "encryption": None,
        "path": PosixPath("/content/sample_data/RES 02-02-2024 - ACOMPAÑAR BONO DERECHO FIJO.pdf"),
      },
      is_parsed=True,
    ),
    DocStatus(
      content='Signature Not Verified Digitally signed by MARIA DI FILIPPO Date: 2024.05.31 12:58:13 ART \n\n**==> picture [37 x 57] intentionally omitted <==**\n\n## Poder Judicial de la Nación \n\n## JUZGADO CIVIL 58 \n\n1950/2024 \n\nPROVINCIA ART SA c/ INTEGRITY SEGUROS ARGENTINA S.A s/DILIGENCIAS PRELIMINARES \n\nBuenos Aires, de  mayo de 2024.- IGM \n\nI. Por recibido. Téngase presente y hágase saber lo dictaminado por el Sr. Rep. del Fisco. \n\nAUTOS Y VISTOS. \n\nI. Conforme lo dispone el art. 1 de la ley 23.898, todas las actuaciones judiciales que tramitan ante los tribunales nacionales de la Capital Federal estarán sujetas a las tasas que establecen la presente ley, salvo exenciones dispuestas en ésta u otro texto legal. \n\nEn el art. 13 se establecen las exenciones que prevé esta ley, que tiene carácter restrictivo, sin que se encuentre comprendida la accionante. \n\nAdemás, las disposiciones de la ley nº 9434 (art. 4), invocada por la actora, que exime al Banco de la Provincia de Buenos Aires del pago de impuestos, cargas y contribuciones, es una ley local de aplicación en su ámbito territorial y jurídico, sin que puedan extenderse a la jurisdicción nacional (conf. CNCiv. Sala "I", agosto 5-99, causa 55083; íd. Sala "F"· diciembre 30-96, causa 20738; id, id. 293029 "Banco de la Provincia de Buenos Aires c/ Maita, Salvador s/ Ejecución hipotecaria", del 24/4/2000 r. 293029), no siendo admisible tenerla por encuadrada dentro de la enumeración de quienes se encuentran exentas por la ley 23.898 (art. 23) (conf. CNCiv. Sala "K" septiembre 3-98, causa 50481; íd. Sala "M" 31-5- 04, Bco. de la Provincia c/ De Lio, Jesús" La Ley 25-8-04: entre otros). \n\nEn consecuencia, oída que fuera la Sra. Representante del Fisco, no corresponde hacer lugar a lo solicitado a fs. 7/9 punto III. ASI LO DECIDO. Notifíquese. \n\n',
      metadata={
        "format": "PDF 1.7",
        "title": "Despacho CIV 1950/2024 - por recibido. rechaza execion tasa judicial",
        "author": "",
        "subject": "",
        "keywords": "",
        "creator": "",
        "producer": "openhtmltopdf.com; modified using iText 2.1.7 by 1T3XT",
        "creationDate": "D:20240531125813-03'00'",
        "modDate": "D:20240531125813-03'00'",
        "trapped": "",
        "encryption": None,
        "path": PosixPath("/content/sample_data/RES 31-05-2024 - POR RECIBIDO. RECHAZA EXECION TASA JUDICIAL.pdf"),
      },
      is_parsed=True,
    ),
    DocStatus(
      content="Signature Not Verified Digitally signed by NATACHA GUASTELLA Date: 2024.05.10 16:45:47 ART \n\n**==> picture [37 x 57] intentionally omitted <==**\n\nJUZGADO CIVIL 58 \n\n1950/2024 \n\nPROVINCIA ART SA c/ INTEGRITY SEGUROS ARGENTINA S.A s/DILIGENCIAS PRELIMINARES \n\nBuenos Aires,     de  mayo de 2024.- IGM \n\nTéngase presente para proveer una vez que los  autos sean devueltos del Rep. Del Fisco, donde fueran remitidos  con fecha 05/04 /24. \n\n#38617791#411330538#20240510102530103 \n\n",
      metadata={
        "format": "PDF 1.7",
        "title": "Despacho CIV 1950/2024 - ESCRITOS. DESPACHO DE ESCRITO SUELTO",
        "author": "",
        "subject": "",
        "keywords": "",
        "creator": "",
        "producer": "openhtmltopdf.com; modified using iText 2.1.7 by 1T3XT",
        "creationDate": "D:20240510164245-03'00'",
        "modDate": "D:20240510164547-03'00'",
        "trapped": "",
        "encryption": None,
        "path": PosixPath("/content/sample_data/RES 10-05-2024 - TÉNGASE PRESENTE.pdf"),
      },
      is_parsed=True,
    ),
  ]

  kickoff_state: JudicialNotificationState = JudicialNotificationState(parsed_docs=uploaded_docs)
  config: RunnableConfig = RunnableConfig(configurable={"thread_id": str(uuid4())[:5]})
  for event in graph.stream(kickoff_state, config=config, stream_mode="updates"):
    rprint(f"{event}\n\n")

  snapshot: StateSnapshot = graph.get_state(config)
  rprint(f"\n\n[bold cyan]{'===' * 15}[/]\n\n[bold sky_blue2]EXTRAIDAS:[/]\n", snapshot.values["extracted_resolutions"])
  rprint(f"\n\n[bold cyan]{'===' * 15}[/]\n\n[bold yellow]CLASIFICADAS:[/]\n", snapshot.values["classified_resolutions"])
  rprint(f"\n\n\n\n[bold orange1]{'===' * 15}[/]\n\n[bold sea_green1]SNAPSHOT:[/]\n", snapshot.values)
