"""
retrieval.py — Recuperación de Contexto Semántico con FAISS (IE4)

Vectoriza reportes históricos con embeddings de OpenAI y los indexa
en FAISS para búsqueda semántica (RAG). Permite al agente comparar
el período actual con patrones históricos similares.
"""

import os
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever


FAISS_INDEX_PATH = os.path.join(
    os.path.dirname(__file__), "..", "outputs", "faiss_index"
)
REPORTES_DIR = os.path.join(
    os.path.dirname(__file__), "..", "data", "reportes_historicos"
)


def _crear_embeddings() -> OpenAIEmbeddings:
    """Crea el modelo de embeddings apuntando a GitHub Models."""
    return OpenAIEmbeddings(
        base_url=os.getenv("OPENAI_BASE_URL", "https://models.inference.ai.azure.com"),
        api_key=os.getenv("GITHUB_TOKEN"),
        model="text-embedding-3-small",
    )


def _cargar_reportes_historicos() -> list[Document]:
    """Carga todos los .txt de la carpeta reportes_historicos/ como Documents."""
    if not os.path.exists(REPORTES_DIR):
        return []

    docs = []
    for nombre in os.listdir(REPORTES_DIR):
        if not nombre.endswith(".txt"):
            continue
        ruta = os.path.join(REPORTES_DIR, nombre)
        with open(ruta, "r", encoding="utf-8") as f:
            contenido = f.read()
        docs.append(Document(
            page_content=contenido,
            metadata={"source": nombre, "tipo": "reporte_historico"},
        ))
    return docs


def construir_indice() -> FAISS:
    """
    Construye y persiste el índice FAISS desde los reportes históricos.
    Si ya existe un índice en disco, lo carga directamente.
    """
    embeddings = _crear_embeddings()

    # Si ya existe índice guardado, cargarlo
    if os.path.exists(FAISS_INDEX_PATH):
        print("📂 Cargando índice FAISS existente desde disco...")
        return FAISS.load_local(
            FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True
        )

    # Construir desde cero
    print("🔨 Construyendo índice FAISS desde reportes históricos...")
    documentos = _cargar_reportes_historicos()

    if not documentos:
        print("⚠️  No hay reportes históricos. Creando índice con documento de ejemplo.")
        documentos = [Document(
            page_content=(
                "Reporte de referencia: En períodos de alta volatilidad como Q2 2024, "
                "las ventas mostraron caídas de hasta 15% seguidas de recuperación en Q3. "
                "Las anomalías en costos operativos generalmente preceden caídas en margen bruto."
            ),
            metadata={"source": "referencia_base.txt", "tipo": "reporte_historico"},
        )]

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    fragmentos = splitter.split_documents(documentos)

    indice = FAISS.from_documents(fragmentos, embeddings)
    os.makedirs(FAISS_INDEX_PATH, exist_ok=True)
    indice.save_local(FAISS_INDEX_PATH)
    print(f"✅ Índice FAISS guardado ({len(fragmentos)} fragmentos vectorizados)")
    return indice


def obtener_retriever(k: int = 3) -> VectorStoreRetriever:
    """
    Retorna un retriever semántico configurado con k=3 documentos más relevantes.
    Es el componente RAG del agente (IE4).
    """
    indice = construir_indice()
    return indice.as_retriever(search_kwargs={"k": k})


def agregar_reporte_al_indice(contenido: str, nombre: str) -> None:
    """
    Agrega un nuevo reporte al índice FAISS para aprendizaje continuo.
    Permite que el agente aprenda de los reportes que genera.
    """
    embeddings = _crear_embeddings()
    nuevo_doc = Document(
        page_content=contenido,
        metadata={"source": nombre, "tipo": "reporte_generado"},
    )
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    fragmentos = splitter.split_documents([nuevo_doc])

    if os.path.exists(FAISS_INDEX_PATH):
        indice = FAISS.load_local(
            FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True
        )
        indice.add_documents(fragmentos)
    else:
        indice = FAISS.from_documents(fragmentos, embeddings)

    indice.save_local(FAISS_INDEX_PATH)
    print(f"📚 Reporte '{nombre}' agregado al índice FAISS.")
