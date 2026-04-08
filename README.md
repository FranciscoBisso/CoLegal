# ⚖️ CoLegal: Judicial Dispatch Administrator

[![Python](https://img.shields.io/badge/Python-3.13+-blue.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Framework-LangGraph-orange.svg?style=flat-square)](https://docs.langchain.com/oss/python/langgraph/overview)

**High-performance intelligent system for the processing and orchestration of judicial dispatches.**

This project uses **LangGraph** to implement a robust data extraction workflow, designed to handle complex documents, low-quality scans, and massive parallel processing. The primary goal is to transform judicial dispatches (PDFs) into high-fidelity structured data.

---

## 🚀 Core Capabilities

The system implements an advanced pre-processing pipeline that ensures information integrity before LLM analysis:

- **Parallel Orchestration (Fan-out/Fan-in)**: Processes multiple documents simultaneously, optimizing response times and leveraging provider rate limits to the fullest.
- **Smart Parsing (Multi-strategy)**:
  - **Level 1 (Direct)**: Structured Markdown extraction using `PyMuPDF4LLM`.
  - **Level 2 (OCR Fallback)**: Automatic detection of corrupt or insufficient text with intelligent fallback to `RapidOCR`.
- **Legal Quality Validation**: Heuristic filters based on valid character ratios and critical keyword detection to discard irrelevant or poorly processed content.
- **Traceability & Checkpointing**: Full state persistence (_checkpointing_) enabling detailed audits of every step in the graph.

---

## 📂 Project Organization

```text
.
├── graph.py               # Main orchestrator (Global Orchestration)
├── try_me.py               # Interactive entry-point with Rich visualization
├── subgraphs/             # Encapsulated modular logic
│   ├── pdf2doc.py         # Sub-graph: Document conversion and validation
│   └── doc2rulings.py     # Sub-graph: Resolution and metadata extraction
├── schemas/               # Pydantic models and state Reducers
├── prompts/               # Markdown templates for LLMs
├── utils/                 # Helpers, LLM configuration, and terminal UI
└── sample_notifications/  # Repository for test documents (PDFs)
```

---

## 🛠️ Installation and Setup

### Requirements

- **Python 3.13+**
- **[uv](https://docs.astral.sh/uv/)** (Recommended for ultra-fast dependency management).

### Configuration

```bash
# 1. Clone and enter the repository
git clone https://github.com/francisco-bisso/administrador_de_notificaciones.git
cd administrador_de_notificaciones

# 2. Install dependencies
uv sync

# 3. Setup environment
cp .env.example .env
# Edit .env with your GOOGLE_API_KEY or GROQ_API_KEY
```

---

## 💻 Interactive Usage

To run the pipeline and see results in real-time with an enriched terminal interface:

```bash
uv run try_me.py
```

The `try_me.py` script allows you to:

- View processed content (clean Markdown).
- Inspect extracted judicial resolutions.
- Review errors and graph states.

---

## 📦 Tech Stack

- **[LangGraph](https://langchain-ai.github.io/langgraph/) & [LangChain](https://www.langchain.com/)**: State graph orchestration and prompt abstraction.
- **PDF Parsing**:
  - **[PyMuPDF4LLM](https://pymupdf.readthedocs.io/en/latest/pymupdf4llm/index.html)**: PDF parsing optimized for LLMs.
  - **[RapidOCR](https://rapidai.github.io/RapidOCRDocs/latest/)**: Lightweight and efficient OCR engine for fallbacks.
- **[Rich](https://rich.readthedocs.io/en/stable/index.html)**: Terminal User Interface (TUI) for advanced visual feedback.

---

_Developed with a focus on technical efficiency and legal precision._
