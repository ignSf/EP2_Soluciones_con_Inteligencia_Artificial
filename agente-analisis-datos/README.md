# Agente de Análisis de Datos Organizacionales 📊🤖

Este proyecto corresponde a la **Evaluación Parcial 2 (EP2) de la asignatura Ingeniería de Soluciones con IA (ISY0101)**. Implementa un agente funcional basado en el framework **LangChain** que utiliza herramientas para consultar métricas, analizarlas, detectar anomalías, recuperar historial semántico y generar reportes.

## Indicadores de Evaluación Cubiertos (100%)

- **IE1:** 5 Herramientas personalizadas con autonomía (`tools.py`).
- **IE2:** Integración robusta de LangChain y GitHub Models (GPT-4o).
- **IE3:** Memoria a corto plazo (buffer) y largo plazo (persistencia en JSON por sesión) (`memory.py`).
- **IE4:** Recuperación de contexto semántico (RAG) usando FAISS y OpenAI Embeddings (`retrieval.py`).
- **IE5:** Planificación clara usando un prompt estructurado (ReAct).
- **IE6:** Toma de decisiones adaptativa, demostrada en el notebook `demo.ipynb`.
- **IE7:** Este archivo README detallado y diagrama de orquestación en la carpeta `diagrams/`.
- **IE8:** Justificación del stack técnico y diseño (ver Informe).
- **IE9/IE10:** Redacción y documentación técnica clara y precisa.

---

## 🛠 Arquitectura

El diagrama completo se encuentra en `diagrams/arquitectura.md` (formato Mermaid). 

El agente utiliza el patrón **ReAct** (Razonamiento y Actuación), donde primero planifica sus pasos leyendo un CSV, analizando tendencias, buscando en el historial mediante RAG y finalmente exportando reportes de texto o PDF de forma autónoma.

## 🚀 Requisitos e Instalación

### 1. Clonar y preparar entorno
Asegúrese de tener **Python 3.10 o superior** instalado.
```bash
git clone <url_del_repositorio>
cd agente-analisis-datos
pip install -r requirements.txt
```

### 2. Configurar Variables de Entorno
Cree un archivo `.env` en la raíz del proyecto (puede basarse en `.env.example`):
```env
GITHUB_TOKEN=tu_token_de_github_aqui
OPENAI_BASE_URL=https://models.inference.ai.azure.com
```

---

## 💻 Uso y Ejecución

El proyecto puede usarse de dos formas: a través del script interactivo de chat o viendo los ejemplos y pruebas en el Notebook interactivo.

### Opción A: Consola Interactiva
Ejecute el agente principal que cargará todas las herramientas, la memoria y el sistema RAG:
```bash
python agent/main.py
```
**Ejemplos de prompts que puedes usar:**
- *"Hola, haz un análisis del archivo ventas_mayo.csv"*
- *"¿Hubo alguna anomalía en mayo? Si es así, compárala con el historial y genera un reporte en PDF."*
- *"Analiza servicio_cliente_mayo.csv y dime qué patrón encuentras."*

**Comandos del chat interactivo:**
- `memoria`: Muestra el historial reciente en el buffer de corto plazo.
- `sesiones`: Lista el historial de sesiones almacenadas en disco.
- `salir`: Termina la sesión guardando la memoria en disco.

### Opción B: Notebook Demostrativo
El archivo `notebooks/demo.ipynb` contiene casos de uso paso a paso que demuestran la adaptación del agente a diferentes situaciones (IE6).
1. Instale Jupyter si no lo tiene: `pip install jupyter`
2. Ejecute: `jupyter notebook notebooks/demo.ipynb`

---

## 🧪 Pruebas Unitarias

El proyecto cuenta con un conjunto de pruebas automatizadas (tests unitarios) para asegurar el funcionamiento de las herramientas y la memoria sin hacer llamadas innecesarias a la API (lo que ahorra tokens).

Para ejecutar las pruebas:
```bash
python -m pytest tests/test_agent.py -v
```

---

## 📂 Estructura del Proyecto
```
agente-analisis-datos/
├── agent/                  # Módulos del agente
│   ├── main.py             # Punto de entrada y prompt ReAct
│   ├── memory.py           # Gestión de memoria (corto y largo plazo)
│   ├── retrieval.py        # Módulo RAG con FAISS
│   └── tools.py            # Herramientas (leer CSV, graficar, PDF, etc.)
├── data/                   # Datos de la organización
│   ├── metricas/           # Archivos CSV para análisis
│   └── reportes_historicos/# Historial en texto para RAG
├── diagrams/               # Diagramas de la solución
│   └── arquitectura.md     # Diagrama en formato Mermaid
├── notebooks/              # Ejemplos y casos de uso
│   └── demo.ipynb          # Notebook de demostración para el IE6
├── outputs/                # Artefactos generados (PDFs, gráficos, logs)
│   └── sesiones/           # Archivos de memoria persistente por sesión
├── tests/                  # Pruebas automatizadas del sistema
├── .env.example            # Plantilla de variables de entorno
└── requirements.txt        # Dependencias de Python
```

---
**Nota:** Al ejecutar la herramienta RAG, se creará automáticamente un directorio `outputs/faiss_index` donde se persistirán los vectores generados para evitar re-cálculos futuros.
