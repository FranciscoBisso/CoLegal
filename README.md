# ⚖️ CoLegal: Administrador de Despachos Judiciales

[![Python](https://img.shields.io/badge/Python-3.13+-blue.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Framework-LangGraph-orange.svg?style=flat-square)](https://docs.langchain.com/oss/python/langgraph/overview)

**CoLegal** es un sistema inteligente de alto rendimiento diseñado para la automatización y estructuración de despachos judiciales en la **Justicia Nacional Argentina**. Utilizando arquitecturas de grafos de estado (**LangGraph**), el sistema orquesta un flujo de trabajo avanzado que transforma documentos jurídicos complejos (PDFs) en activos de datos estructurados con alta fidelidad legal.

---

## 🏗️ Arquitectura del Sistema

El sistema opera bajo un modelo de orquestación global que coordina sub-grafos especializados mediante mecanismos de ejecución paralela (*fan-out/fan-in*):

```mermaid
graph TD
    Start((Inicio)) --> LoadPDFs[Carga masiva de PDFs]
    LoadPDFs --> Subgraph_PDF[Sub-grafo: pdf2doc]
    
    subgraph Subgraph_PDF [Procesamiento de Documentos]
        P1[PyMuPDF4LLM] -- Éxito --> Validate[Validación de Calidad]
        P1 -- Fallo/Baja Calidad --> OCR[RapidOCR Fallback]
        OCR --> Validate
    end
    
    Validate --> Subgraph_Doc[Sub-grafo: doc2rulings]
    
    subgraph Subgraph_Doc [Inteligencia Legal]
        D1[Parsing Estructural] --> D2[Extracción Silogística]
        D2 --> D3[Clasificación en Paralelo]
    end
    
    D3 --> End((Consolidación Final))

    style Subgraph_PDF fill:#f9f,stroke:#333,stroke-width:2px
    style Subgraph_Doc fill:#bbf,stroke:#333,stroke-width:2px
```

---

## 🧠 Inteligencia Legal Aplicada

A diferencia de un extractor genérico, **CoLegal** está fundamentado en la dogmática procesal civil y comercial:

### 1. Estrategia de Parsing Multinivel

Dada la heterogeneidad de los documentos judiciales (desde escaneos antiguos hasta PDFs digitales), implementamos una estrategia híbrida:

1. **Extracción Semántica**: Prioriza la estructura Markdown para mantener jerarquías de texto.
2. **Validación Heurística**: Evalúa ratios de legibilidad y presencia de palabras clave esenciales.
3. **Resiliencia vía OCR**: Dispara motores de visión computacional si la capa textual es corrupta.

### 2. Extracción Silogística Judicial

El sistema no solo extrae texto; identifica la estructura lógica detrás de cada decisión del magistrado:

- **Plataforma Jurídica**: Identificación del fundamento legal.
- **Plataforma Fáctica**: Captura de los hechos intra y extra procesales.
- **Conclusión**: La resolución judicial expresada de forma fidedigna.

### 3. Clasificación Procesal Nacional

Categoriza cada resolución detectada según el régimen procesal nacional:

- **Providencias simples**: Trámite e impulso procesal.
- **Sentencias interlocutorias**: Resoluciones con sustanciación previa.
- **Sentencias homologatorias**: Validación de acuerdos y transacciones.
- **Sentencias definitivas**: Resolución del fondo del litigio.

---

## 📂 Organización del Proyecto

```text
.
├── graph.py               # Orquestador principal (Grafos de Estado)
├── try_me.py              # Interfaz de pruebas con visualización `Rich`
├── subgraphs/             # Módulos de lógica encapsulada
│   ├── pdf2doc.py         #   Pipeline de carga y OCR
│   └── doc2rulings.py     #   Análisis legal y extracción estructurada
├── schemas/               # Modelos Pydantic y lógica de reducción
│   ├── doc2rulings.py     #   Esquemas de resoluciones y silogismos
│   └── shared.py          #   Tipos comunes y manejo de errores
├── prompts/               # Ingeniería de Prompts adaptada a la justicia nacional argentina.
└── utils/                 #   Helpers técnicos e interfaz visual (TUI)
```

---

## 🛠️ Instalación y Configuración

### Requisitos

- **Python 3.13+**
- **[uv](https://docs.astral.sh/uv/)** (Gestor de paquetes).

### Configuración

```bash
# 1. Clonar y entrar al repositorio
git clone https://github.com/francisco-bisso/CoLegal.git
cd CoLegal

# 2. Instalar dependencias
uv sync

# 3. Configurar entorno
cp .env.example .env
# Editar .env con tu GOOGLE_API_KEY o GROQ_API_KEY
```

---

## 💻 Uso Interactivo

Ejecuta el entorno de demostración para procesar los ejemplos incluidos en la carpeta `/pdf`:

```bash
uv run try_me.py
```

El script `try_me.py` permite:

- Visualizar el contenido procesado (Markdown limpio).
- Inspeccionar las resoluciones judiciales extraídas y clasificadas.
- Revisar errores y estados detallados del grafo.

---

## 📦 Stack Tecnológico

- **[LangGraph](https://langchain-ai.github.io/langgraph/) & [LangChain](https://www.langchain.com/)**: Orquestación de grafos de estado y abstracción de prompts.
- **Procesamiento de PDF**:
  - **[PyMuPDF4LLM](https://pymupdf.readthedocs.io/en/latest/pymupdf4llm/index.html)**: Parsing de PDF optimizado para LLMs.
  - **[RapidOCR](https://rapidai.github.io/RapidOCRDocs/latest/)**: Motor de OCR ligero y eficiente para fallbacks.
- **[Rich](https://rich.readthedocs.io/en/stable/index.html)**: Interfaz de usuario de terminal (TUI) para feedback visual avanzado.

---

Desarrollado con el foco puesto en la **eficiencia técnica** y la **precisión jurídica** argentina.
