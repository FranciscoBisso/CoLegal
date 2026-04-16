# ⚖️ CoLegal: Administrador de Despachos Judiciales

[![Python](https://img.shields.io/badge/Python-3.13+-blue.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Framework-LangGraph-orange.svg?style=flat-square)](https://docs.langchain.com/oss/python/langgraph/overview)

**Sistema inteligente de alto rendimiento para el procesamiento, análisis y orquestación de despachos judiciales de la Justicia Nacional Argentina.**

Este proyecto utiliza **LangGraph** para implementar un flujo de trabajo avanzado de extracción de datos, diseñado para manejar documentos complejos, escaneos de baja calidad y procesamiento masivo en paralelo. El objetivo principal es transformar despachos judiciales (PDFs) en datos estructurados de alta fidelidad, con un enfoque específico en la dogmática jurídica procesal argentina.

---

## 🚀 Capacidades Principales

El sistema implementa una arquitectura sofisticada que garantiza la integridad de la información y la precisión legal:

- **Orquestación en Paralelo (Fan-out/Fan-in)**: Procesa múltiples documentos simultáneamente, optimizando los tiempos de respuesta y aprovechando al máximo los límites de tasa (*rate limits*) de los proveedores de LLM.
- **Parsing Inteligente (Estrategia Multinivel)**:
  - **Nivel 1 (Directo)**: Extracción de Markdown estructurado mediante `PyMuPDF4LLM`.
  - **Nivel 2 (OCR Fallback)**: Detección automática de texto corrupto o insuficiente con transición inteligente a `RapidOCR`.
- **Estructura Silogística**: Extracción de resoluciones basada en el silogismo jurídico (Plataforma Normativa, Plataforma Fáctica y Conclusión), garantizando que el razonamiento judicial sea capturado con precisión.
- **Clasificación Automática**: Categorización de resoluciones según el régimen procesal nacional (Providencias simples, Sentencias interlocutorias, homologatorias o definitivas).
- **Validación de Calidad Legal**: Filtros heurísticos basados en ratios de caracteres válidos y detección de palabras clave críticas para descartar contenido irrelevante o mal procesado.
- **Trazabilidad y Checkpointing**: Persistencia total del estado, permitiendo auditorías detalladas de cada paso en el grafo.

---

## 📂 Organización del Proyecto

```text
.
├── graph.py               # Orquestador principal (Orquestación Global)
├── try_me.py              # Punto de entrada interactivo con visualización Rich
├── subgraphs/             # Lógica modular encapsulada
│   ├── pdf2doc.py         # Sub-grafo: Conversión de documento y validación
│   └── doc2rulings.py     # Sub-grafo: Extracción de resoluciones y metadatos
├── schemas/               # Modelos Pydantic y Reducers de estado
├── prompts/               # Plantillas Markdown para los LLMs
├── utils/                 # Helpers, configuración de LLM e interfaz de terminal
└── sample_notifications/  # Repositorio de documentos de prueba (PDFs)
```

---

## 🛠️ Instalación y Configuración

### Requisitos

- **Python 3.13+**
- **[uv](https://docs.astral.sh/uv/)** (Recomendado para una gestión de dependencias ultra-rápida).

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

Para ejecutar el pipeline y ver los resultados en tiempo real con una interfaz enriquecida en la terminal:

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
