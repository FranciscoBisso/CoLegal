# ⚖️ Administrador de Notificaciones Judiciales

Sistema inteligente de alto rendimiento para el procesamiento y orquestación de notificaciones judiciales. Este proyecto utiliza **LangGraph** para implementar un workflow robusto de extracción de datos, diseñado para manejar documentos complejos, escaneos de baja calidad y procesamiento paralelo.

---

## 🚀 Capacidades Core

El sistema implementa un pipeline de pre-procesamiento avanzado que garantiza la integridad de la información antes de su análisis por LLMs:

1. **Orquestación en Paralelo**: Procesa múltiples documentos simultáneamente utilizando mecanismos de *fan-out/fan-in* en LangGraph.
2. **Parsing Inteligente (Multi-estrategia)**:
    - **Nivel 1 (Directo)**: Extracción de Markdown estructurado con `PyMuPDF4LLM`.
    - **Nivel 2 (Fallback OCR)**: Detección automática de texto corrupto o insuficiente con fallback a `RapidOCR`.
3. **Validación de Calidad**: Filtros heurísticos basados en ratio de caracteres válidos y detección de palabras clave críticas.
4. **Trazabilidad Total**: Sistema de check-pointing mediante `MemorySaver` para persistencia y depuración de estados.

---

## 🏗️ Arquitectura del Sistema

La lógica del proyecto se organiza en una estructura modular y escalable:

- **`graph.py`**: El orquestador principal que define el flujo global, gestiona el estado compartido y coordina la paralelización de tareas.
- **`subgraphs/doc2rulings.py`**: Sub-grafo especializado en la extracción, análisis y clasificación de resoluciones judiciales.
- **`subgraphs/pdf2doc.py`**: Sub-grafo especializado en la conversión de PDF a Documento. Implementa la lógica de reintento, validación y fallback a OCR.
- **`schemas/`**: Definiciones de estado (Pydantic models) y reducers personalizados para el manejo atómico de resultados.
- **`utils.py`**: Motor de utilidades para limpieza de texto, validación de contenido e inicialización de proveedores de LLM (Google AI, Groq).

---

## 🛠️ Instalación y Setup

### Requisitos

- **Python 3.13+**
- [uv](https://github.com/astral-sh/uv) para gestión de dependencias.

### Configuración

```bash
# 1. Clonar y entrar al repositorio
git clone https://github.com/francisco-bisso/administrador_de_notificaciones.git
cd administrador_de_notificaciones

# 2. Instalar dependencias
uv sync

# 3. Configurar entorno
cp .env.example .env
# Edita .env con tus GOOGLE_API_KEY o GROQ_API_KEY
```

---

## 💻 Uso

### Ejecución del Pipeline

Para procesar todos los documentos dentro de `sample_notifications/`:

```bash
uv run graph.py
```

El sistema mostrará una visualización enriquecida en la terminal (vía `Rich`) con el estado de cada documento procesado, indicando si se utilizó la extracción directa o el fallback OCR.

---

## 📦 Dependencias Principales

- **LangGraph & LangChain**: Orquestación de grafos de estado y abstracción de prompts.
- **PyMuPDF4LLM**: Parsing de PDF optimizado para LLMs.
- **RapidOCR**: Motor de OCR liviano y eficiente para fallbacks.
- **Trustcall**: Extracción estructurada (vía utilidades).
- **Rich**: Interfaz de usuario avanzada en terminal.

---

## 🗺️ Roadmap

- [ ] Integración del módulo de clasificación legal de resoluciones.
- [ ] ...

---
*Desarrollado con foco en la precisión jurídica y eficiencia técnica.*
