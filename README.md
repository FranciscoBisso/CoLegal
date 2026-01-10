# Administrador de Notificaciones Judiciales

Sistema inteligente para el procesamiento automatizado de notificaciones judiciales utilizando LLMs. Este proyecto emplea LangGraph para orquestar un workflow que extrae, analiza y clasifica resoluciones judiciales contenidas en documentos PDF según la clasificación del [Código Procesal Civil y Comercial de la Nación](https://servicios.infoleg.gob.ar/infolegInternet/anexos/15000-19999/16547/texact.htm).

---

## 1. Capacidades core 🚀

El administrador procesa notificaciones judiciales mediante un pipeline que:

1. 📄 **Parsea PDFs:** para extraer el contenido textual (con OCR cuando es necesario)
2. 🧠 **Extrae resoluciones:** identifica y separa automáticamente
3. 🏷️ **Clasifica resoluciones:** según su tipo legal (providencia simple, sentencia interlocutoria, sentencia homologatoria o sentencia definitiva)

El sistema utiliza paralelización para procesar múltiples documentos simultáneamente y mantiene checkpointing para trazabilidad completa del workflow.

---

## 2. Arquitectura del sistema 🏗️

El sistema opera mediante tres grafos interconectados que garantizan escalabilidad y trazabilidad:

- **`parser_graph`** (`pdf_parser_with_parallelization.py`): Carga y parsea PDFs en paralelo
- **`manager_graph`** (`notifications_manager.py`): Extrae y clasifica resoluciones usando LLMs
- **`orchestrator_graph`** (`orchestrator.py`): Coordina el flujo completo entre parser y manager

---

## 3. Requisitos e instalación 🛠️

### 3.1 Pre-requisitos

- Python 3.13+
- [uv](https://github.com/astral-sh/uv) (gestor de paquetes ultrarrápido)

### 3.2 Setup

```bash
# Clonar el repositorio
git clone https://github.com/francisco-bisso/administrador_de_notificaciones.git
cd administrador_de_notificaciones

# Instalar dependencias con uv
uv sync

# Configurar variables de entorno
cp .env.example .env  # Crear archivo .env con tus API keys
```

### 3.3 Variables de entorno

- `GOOGLE_API_KEY`: API key de Google AI
- `GROQ_API_KEY`: API key de Groq

---

## 4. Uso 💻

### 4.1 Flujo completo

```bash
uv run orchestrator.py
```

Procesa los PDFs en el directorio `sample_notifications/`.

---

### 4.2 Ejecutar componentes individuales

Ideal para debugging o procesos específicos:

- Solo Parsing: `uv run pdf_parser_with_parallelization.py`
- Solo Clasificación: `uv run notifications_manager.py` (Requiere estados previos guardados)

```bash
# Solo parsear PDFs
uv run pdf_parser_with_parallelization.py

# Solo procesar notificaciones (requiere docs ya parseados)
uv run notifications_manager.py
```

---

## 5. Dependencias principales 📦

- **`LangChain`** & **`LangGraph`**: orquestación del workflow con LLMs
- **`Trustcall`**: extracción estructurada confiable
- **`PyMuPDF`** & **`PyMuPDF4LLM`**: parsing de PDFs
- **`RapidOCR`**: reconocimiento óptico de caracteres
- **`Rich`**: visualización en terminal
