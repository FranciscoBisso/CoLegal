import datetime
from pathlib import Path, PosixPath
from typing import Literal

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field
from rich.markdown import Markdown as MD
from trustcall import ExtractionInputs, ExtractionOutputs, create_extractor

from prompts import (
	# extraction_instructions_v1,
	# extraction_instructions_v2,
	# extraction_instructions_v3,
	# extraction_instructions_v4,
	# extraction_instructions_v5,
	extraction_instructions_v6,
)
from utils import ChatGoogleGenerativeAI, ChatGroq, DocStatus, rprint, select_llm

load_dotenv()

parsed: dict[Literal["parsed_docs"], list[DocStatus]] = {
	"parsed_docs": [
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
			content='**==> picture [37 x 57] intentionally omitted <==**\n\n## JUZGADO CIVIL 58 \n\n1950/2024 \n\nPROVINCIA ART SA c/ INTEGRITY SEGUROS ARGENTINA S.A s/DILIGENCIAS PRELIMINARES \n\nBuenos Aires,     de abril de 2024.- IGM \n\nI.- AUTOS Y VISTOS:CONSIDERNADO: \n\nCon el nombre de "medidas preparatorias", "diligencias preliminares preparatorias", "diligencias preparatorias" y otros menos aptos, se conoce una serie de posibilidades que se presentan a quien pretende demandar o quien, con fundamento, prevea que será demandado, para poder obtener una serie de datos o elementos necesarios para la acción y sin los cuales la misma no puede llevarse a cabo, o la defensa no pueda estructurarse(conf.Falcón, Enrique M. "Código Procesal Civil y Comercial de la Nación, anotado, concordado y comentado",pág.586). \n\nEl art.323 del cód. procesal enumera en once incisos las distintas situaciones que permiten, a quienes están legitimados para actuar como partes en un juicio futuro, prepararlo mediante medidas preliminares. \n\nSi bien reiteradamente se ha dicho que tal enumeración no es restrictiva "ni taxativa",ello no impide considerar que se trata de medidas de excepción, puesto que es responsabilidad de las partes y sus letrados la colección de elementos y pruebas necesarios para promover y sustentar el proceso mediante la actividad extrajudicial previa acorde a la causa(conf.Fenochietto, Carlos E."Código Procesal civil y Comercial de la Nación, comentado, concordado y anotado", pág.287/8). \n\nSentado ello, atento a las particularidades circunstancias del caso, en especial lo manifestado en el punto IV, corresponde admitir la diligencia preliminar solicitada. \n\nEn consecuencia, líbrese oficio con arreglo a la ley 22.172, a INTEGRITY SEGUROS ARGENTINA S.A a fin de que remita todo  antecedente sobre el siniestro de fecha 01/02/2022 entre el Sr. PALERMO LUCAS MAXIMILIANO -CUIL:20-27344047-0 (registrado bajo el número de siniestro 2136392) y el rodado dominio \n\nHUF-694, con seguro deresponsabilidad civil contra terceros vigente de dicha compañia. LO QUE ASÍ RESUELVO. \n\nII.- Del pedido de eximición de tasa, córrase vista al Sra. \n\nRep del Fisco. \n\nSignature Not Verified Digitally signed by MARIA DI FILIPPO Date: 2024.04.04 19:59:28 ART \n\n#38617791#405809568#20240404095346535 \n\n',
			metadata={
				"format": "PDF 1.7",
				"title": "Despacho CIV 1950/2024 - DILIGENCIA PRELIMINAR",
				"author": "",
				"subject": "",
				"keywords": "",
				"creator": "",
				"producer": "openhtmltopdf.com; modified using iText 2.1.7 by 1T3XT",
				"creationDate": "D:20240404195928-03'00'",
				"modDate": "D:20240404195928-03'00'",
				"trapped": "",
				"encryption": None,
				"path": PosixPath("/content/sample_data/RES 04-04-2024 - DILIGENCIA PRELIMINAR.pdf"),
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
		DocStatus(
			content='Poder Judicial de la Nacion\nJUZGADOCIVIL58\n1950/2024\nPROVINCIAARTSAc/INTEGRITYSEGUROSARGENTINA\nS.As/DILIGENCIASPRELIMINARES\nBuenos Aires, de abril de 2024.- IGM\nI.- AUTOSYVISTOS:CONSIDERNADO:\nCon el nombre de "medidas preparatorias", "diligencias\naptos, se conoce una serie de posibilidades que se presentan a quien\npretende demandar o quien, con fundamento, prevea que sera\ndemandado,para poder obtener una serie de datos o elementos\nnecesarios para la accion y sin los cuales la misma no puede llevarse a\ncabo, o la defensa no pueda estructurarse(conf.Falcon, Enrique M.\n"Codigo Procesal Civil y Comercial de la Nacion, anotado,\nconcordado y comentado",pag.586).\nEl art.323 del cod. procesal enumera en once incisos las\ndistintas situaciones que permiten, a quienes estan legitimados para\nactuar como partes en un juicio futuro, prepararlo mediante medidas\npreliminares.\nSi bien reiteradamente se ha dicho que tal enumeracion\nmedidas de excepcion, puesto que es responsabilidad de las partes y\nsus letrados la coleccion de elementos y pruebas necesarios para\npromover y sustentar el proceso mediante la actividad extrajudicial\nprevia acorde a la causa(conf.Fenochietto, Carlos E."Codigo Procesal\ncivil y Comercial de la Nacion, comentado, concordado y anotado",\npag.287/8).\nSentado ello, atento a las particularidades circunstancias\ndel caso, en especial lo manifestado en el punto IV, corresponde\nadmitir la diligencia preliminar solicitada.\nEn consecuencia, librese oficio con arreglo a la ley\n22.172, a INTEGRITY SEGUROS ARGENTINA S.A a fin de que\nremita todoantecedente sobre el siniestrodefecha 01/02/2022entre\nel Sr.PALERMOLUCAS MAXIMILIANO -CUIL:20-27344047-0\n(registrado bajo el numero de siniestro 2136392) y el rodado dominio\n#38617791#405809568#20240404095346535HUF-694, con seguro de responsabilidad civil contra terceros vigente\nde dicha compania. LO QUE ASf RESUELVO.\nII.- Del pedido de eximicion de tasa, corrase vista al Sra.\nRep del Fisco.\nSignature Not Verified\nDigitallysigned byMARIADI\nFILIPPO\nDate:2024.04.049:59:28ART\n#38617791#405809568#20240404095346535',
			metadata={
				"format": "PDF 1.3",
				"title": "Despacho CIV 1950/2024 - DILIGENCIA PRELIMINAR",
				"author": "",
				"subject": "",
				"keywords": "",
				"creator": "",
				"producer": "macOS Versión 15.3 (Fase 24D60) Quartz PDFContext",
				"creationDate": "D:20250210191652Z00'00'",
				"modDate": "D:20250210191652Z00'00'",
				"trapped": "",
				"encryption": None,
				"path": PosixPath("/content/sample_data/BRKN - DILIGENCIA PRELIMINAR.pdf"),
			},
			is_parsed=False,
		),
	]
}


class ResExtraida(BaseModel):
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


class Notificacion(BaseModel):
	"""Esta clase representa la estructura de una notificación judicial

	Attributes:
	  caratula (str): La carátula del expediente, por ej: PÉREZ, JUAN C/ GÓMEZ, JACINTO S/DESALOJO.
	  competencia_material (str): La competencia del juzgado en función de la materia (Civil, Comercial, Contencioso Administrativo, etc).
	  fecha_firma (datetime.datetime): La fecha en que se firma la notificación.
	  firmante (str): El nombre del funcionario que suscribe la notificación.
	  jurisdiccion (str): La competencia del juzgado en función del territorio (Poder Judicial de la Nación, Poder Judicial de la Provincia de Buenos Aires, Poder Judicial de la Ciudad Autónoma de Buenos Aires, etc).
	  num_expediente (str): El número de expediente judicial, por ejemplo: 1234/2023.
	  num_juzgado (int): El número del juzgado.
	  resoluciones_extraidas (list[ResExtraida]): Una lista de objetos `ResExtraida` que representan las decisiones judiciales contenidas en la notificación.
	"""

	caratula: str
	competencia_material: str
	fecha_firma: datetime.datetime
	firmante: str
	jurisdiccion: str
	num_expediente: str
	num_juzgado: int
	resoluciones_extraidas: list[ResExtraida]


notifications: dict[int, DocStatus] = {
	1: parsed["parsed_docs"][0],
	2: parsed["parsed_docs"][1],
	3: parsed["parsed_docs"][2],
	4: parsed["parsed_docs"][3],
	5: parsed["parsed_docs"][4],
	6: parsed["parsed_docs"][5],
}
cwd: Path = Path(__file__).parent
contexto: str = TextLoader(cwd / "marco_conceptual.md").load()[0].page_content
llm: ChatGoogleGenerativeAI | ChatGroq = select_llm(model="gpt120")

extractor: Runnable[ExtractionInputs, ExtractionOutputs] = create_extractor(
	llm, tools=[Notificacion], tool_choice="Notificacion"
)

rprint(
	f"\n\n[bold sea_green1]{'===' * 25}[/]\n\n", MD(notifications[3].content), f"\n\n[bold sea_green1]{'===' * 25}[/]\n\n"
)

prompt: list[AnyMessage] = [
	SystemMessage(extraction_instructions_v6.format(tool_name="Notificacion")),
	HumanMessage(f"\n\n<notificacion>\n{notifications[3].content}\n</notificacion>"),
]

if __name__ == "__main__":
	res: ExtractionOutputs = extractor.invoke(ExtractionInputs(messages=prompt))
	rprint(res["responses"])
	rprint("\n\n", res["messages"][-1].usage_metadata) if res["messages"][-1].usage_metadata else rprint(
		"\n\n", res["messages"][-1].response_metadata
	)
