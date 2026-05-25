"""
tools.py — Herramientas del Agente de Análisis de Datos (IE1)

Define las herramientas (tools) que el agente puede invocar de forma
autónoma para leer, analizar y reportar datos organizacionales.
"""

import os
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # backend sin GUI para servidores
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
from langchain_core.tools import tool


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 1 — Lectura de métricas desde CSV
# ─────────────────────────────────────────────────────────────────────────────
@tool
def leer_datos_csv(nombre_archivo: str) -> str:
    """
    Lee un archivo CSV de métricas desde la carpeta data/metricas/ y
    retorna un resumen estadístico del contenido para que el agente
    pueda analizarlo.

    Args:
        nombre_archivo: Nombre del archivo CSV (ej. 'ventas_mayo.csv').
    Returns:
        Resumen JSON con estadísticas descriptivas y primeras filas.
    """
    base = os.path.join(os.path.dirname(__file__), "..", "data", "metricas")
    ruta = os.path.join(base, nombre_archivo)

    if not os.path.exists(ruta):
        archivos = os.listdir(base)
        return (f"❌ Archivo '{nombre_archivo}' no encontrado. "
                f"Archivos disponibles: {archivos}")

    df = pd.read_csv(ruta)
    df["fecha"] = pd.to_datetime(df["fecha"])

    resumen = {
        "archivo": nombre_archivo,
        "filas": len(df),
        "columnas": list(df.columns),
        "periodo": {
            "inicio": str(pd.Timestamp(df["fecha"].min()).date()),
            "fin":    str(pd.Timestamp(df["fecha"].max()).date()),
        },
        "estadisticas": json.loads(
            df.select_dtypes("number").describe().round(2).to_json()
        ),
        "muestra": json.loads(df.head(3).to_json(orient="records", date_format="iso")),
    }
    return json.dumps(resumen, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 2 — Análisis de tendencias y detección de anomalías
# ─────────────────────────────────────────────────────────────────────────────
@tool
def analizar_tendencias(nombre_archivo: str) -> str:
    """
    Analiza tendencias temporales en un CSV de métricas. Detecta
    incrementos/decrementos significativos, valores atípicos (anomalías)
    y genera un gráfico de línea guardado en outputs/.

    Args:
        nombre_archivo: Nombre del archivo CSV (ej. 'ventas_mayo.csv').
    Returns:
        Análisis de tendencias en texto + ruta del gráfico generado.
    """
    base = os.path.join(os.path.dirname(__file__), "..", "data", "metricas")
    ruta = os.path.join(base, nombre_archivo)

    if not os.path.exists(ruta):
        return f"❌ Archivo '{nombre_archivo}' no encontrado."

    df = pd.read_csv(ruta)
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df.sort_values("fecha")

    columnas_num = df.select_dtypes("number").columns.tolist()
    analisis = {"archivo": nombre_archivo, "tendencias": {}, "anomalias": []}

    for col in columnas_num:
        serie = df[col].dropna()
        if len(serie) < 2:
            continue
        var_pct = ((serie.iloc[-1] - serie.iloc[0]) / abs(serie.iloc[0]) * 100
                   if serie.iloc[0] != 0 else 0)

        # Anomalías: valores fuera de media ± 2*std
        media, std = serie.mean(), serie.std()
        mask_anomalias = (serie < media - 2 * std) | (serie > media + 2 * std)
        anomalias_col = df.loc[mask_anomalias.index[mask_anomalias], ["fecha", col]]

        analisis["tendencias"][col] = {
            "variacion_pct": round(var_pct, 2),
            "direccion": "↑ ALZA" if var_pct > 5 else ("↓ BAJA" if var_pct < -5 else "→ ESTABLE"),
            "minimo": round(float(serie.min()), 2),
            "maximo": round(float(serie.max()), 2),
            "promedio": round(float(serie.mean()), 2),
        }

        if not anomalias_col.empty:
            for _, row in anomalias_col.iterrows():
                analisis["anomalias"].append({
                    "metrica": col,
                    "fecha": str(pd.Timestamp(row["fecha"]).date()),
                    "valor": round(float(row[col]), 2),
                    "desviacion_std": round(abs(row[col] - media) / std, 2),
                })

    # ── Gráfico de tendencias ──────────────────────────────────────────────
    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    nombre_base = nombre_archivo.replace(".csv", "")
    ruta_grafico = os.path.join(output_dir, f"tendencias_{nombre_base}_{timestamp}.png")

    fig, axes = plt.subplots(
        len(columnas_num), 1,
        figsize=(12, 4 * len(columnas_num)),
        sharex=True
    )
    if len(columnas_num) == 1:
        axes = [axes]

    colores = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336"]

    for i, col in enumerate(columnas_num):
        ax = axes[i]
        color = colores[i % len(colores)]
        ax.plot(df["fecha"], df[col], color=color, linewidth=2, marker="o",
                markersize=4, label=col)

        # Resaltar anomalías
        serie = df[col].dropna()
        media, std = serie.mean(), serie.std()
        mask = (df[col] < media - 2 * std) | (df[col] > media + 2 * std)
        ax.scatter(df.loc[mask, "fecha"], df.loc[mask, col],
                   color="red", s=80, zorder=5, label="Anomalía")

        # Banda de rango normal
        ax.axhspan(media - 2 * std, media + 2 * std, alpha=0.08, color=color)
        ax.axhline(media, linestyle="--", color=color, alpha=0.5, linewidth=1)

        ax.set_ylabel(col, fontsize=10)
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_facecolor("#F8F9FA")

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    axes[-1].xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    plt.setp(axes[-1].xaxis.get_majorticklabels(), rotation=45)

    fig.suptitle(f"Análisis de Tendencias — {nombre_base}", fontsize=14,
                 fontweight="bold", y=1.01)
    fig.patch.set_facecolor("#FFFFFF")
    plt.tight_layout()
    plt.savefig(ruta_grafico, dpi=150, bbox_inches="tight")
    plt.close()

    analisis["grafico_generado"] = ruta_grafico
    return json.dumps(analisis, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 3 — Comparación con históricos vía RAG semántico (IE4)
# ─────────────────────────────────────────────────────────────────────────────
@tool
def comparar_con_historico(consulta: str) -> str:
    """
    Realiza una búsqueda semántica en la base de reportes históricos
    (vectorizados con FAISS) para encontrar períodos similares o
    patrones previos relevantes a la consulta actual.

    Args:
        consulta: Descripción de lo que se quiere comparar
                  (ej. 'baja en ventas de Q2 similar al período actual').
    Returns:
        Fragmentos de reportes históricos más relevantes con su similitud.
    """
    from agent.retrieval import obtener_retriever
    retriever = obtener_retriever()
    docs = retriever.invoke(consulta)

    if not docs:
        return "⚠️ No se encontraron reportes históricos relevantes para la consulta."

    resultados = []
    for i, doc in enumerate(docs, 1):
        resultados.append({
            "resultado": i,
            "fuente": doc.metadata.get("source", "desconocido"),
            "contenido": doc.page_content[:500],
            "relevancia": "Alta" if i == 1 else ("Media" if i == 2 else "Baja"),
        })

    return json.dumps({
        "consulta": consulta,
        "resultados_encontrados": len(resultados),
        "reportes_similares": resultados,
    }, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 4 — Generación de reporte ejecutivo en texto
# ─────────────────────────────────────────────────────────────────────────────
@tool
def generar_reporte(titulo: str, contenido: str) -> str:
    """
    Genera y guarda un reporte ejecutivo en formato texto (.txt) en la
    carpeta outputs/ con estructura profesional.

    Args:
        titulo:    Título del reporte (ej. 'Reporte Ejecutivo Mayo 2025').
        contenido: Cuerpo del reporte generado por el agente.
    Returns:
        Ruta del archivo de reporte generado.
    """
    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    nombre = f"reporte_{timestamp}.txt"
    ruta = os.path.join(output_dir, nombre)

    separador = "=" * 60
    cabecera = (
        f"{separador}\n"
        f"  {titulo.upper()}\n"
        f"  Generado por: Agente de Análisis de Datos\n"
        f"  Fecha: {datetime.now().strftime('%d/%m/%Y %H:%M')}\n"
        f"{separador}\n\n"
    )
    pie = (
        f"\n{separador}\n"
        f"  FIN DEL REPORTE\n"
        f"{separador}\n"
    )

    with open(ruta, "w", encoding="utf-8") as f:
        f.write(cabecera + contenido + pie)

    return json.dumps({
        "estado": "✅ Reporte generado exitosamente",
        "archivo": nombre,
        "ruta_completa": ruta,
        "titulo": titulo,
        "caracteres": len(contenido),
    }, ensure_ascii=False)


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 5 — Exportación a PDF profesional
# ─────────────────────────────────────────────────────────────────────────────
@tool
def exportar_pdf(titulo: str, contenido: str, incluir_graficos: bool = False) -> str:
    """
    Exporta el reporte ejecutivo a formato PDF profesional usando
    ReportLab. Si hay gráficos generados previamente, los incluye.

    Args:
        titulo:           Título del reporte.
        contenido:        Contenido del reporte (texto).
        incluir_graficos: Si True, incluye el último gráfico generado.
    Returns:
        Ruta del PDF generado.
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                    HRFlowable, Image as RLImage)

    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    nombre_pdf = f"reporte_{timestamp}.pdf"
    ruta_pdf = os.path.join(output_dir, nombre_pdf)

    doc = SimpleDocTemplate(
        ruta_pdf,
        pagesize=A4,
        rightMargin=2 * cm, leftMargin=2 * cm,
        topMargin=2 * cm, bottomMargin=2 * cm,
    )
    estilos = getSampleStyleSheet()

    # Estilos personalizados
    estilo_titulo = ParagraphStyle(
        "Titulo",
        parent=estilos["Title"],
        fontSize=18, textColor=colors.HexColor("#1A237E"),
        spaceAfter=6,
    )
    estilo_subtitulo = ParagraphStyle(
        "Subtitulo",
        parent=estilos["Normal"],
        fontSize=10, textColor=colors.HexColor("#546E7A"),
        spaceAfter=16,
    )
    estilo_cuerpo = ParagraphStyle(
        "Cuerpo",
        parent=estilos["Normal"],
        fontSize=10, leading=16, spaceAfter=8,
    )

    historia = []

    # Encabezado
    historia.append(Paragraph(titulo, estilo_titulo))
    historia.append(Paragraph(
        f"Generado por Agente de Análisis de Datos — "
        f"{datetime.now().strftime('%d/%m/%Y %H:%M')}",
        estilo_subtitulo
    ))
    historia.append(HRFlowable(width="100%", thickness=2,
                               color=colors.HexColor("#1A237E")))
    historia.append(Spacer(1, 0.4 * cm))

    # Cuerpo — dividir por párrafos
    for parrafo in contenido.split("\n"):
        parrafo = parrafo.strip()
        if not parrafo:
            historia.append(Spacer(1, 0.2 * cm))
            continue
        if parrafo.startswith("##"):
            p = Paragraph(parrafo.lstrip("#").strip(), estilos["Heading2"])
        elif parrafo.startswith("#"):
            p = Paragraph(parrafo.lstrip("#").strip(), estilos["Heading1"])
        else:
            p = Paragraph(parrafo.replace("**", "<b>").replace("**", "</b>"),
                          estilo_cuerpo)
        historia.append(p)

    # Gráficos
    if incluir_graficos:
        graficos = sorted(
            [f for f in os.listdir(output_dir) if f.startswith("tendencias_")],
            reverse=True
        )
        if graficos:
            historia.append(Spacer(1, 0.5 * cm))
            historia.append(Paragraph("Gráficos de Tendencias", estilos["Heading2"]))
            ruta_img = os.path.join(output_dir, graficos[0])
            img = RLImage(ruta_img, width=16 * cm, height=10 * cm)
            historia.append(img)

    # Pie de página
    historia.append(Spacer(1, 0.5 * cm))
    historia.append(HRFlowable(width="100%", thickness=1,
                               color=colors.HexColor("#B0BEC5")))
    historia.append(Paragraph(
        "ISY0101 — Ingeniería de Soluciones con IA | EP2 — Agente de Análisis de Datos",
        ParagraphStyle("Pie", parent=estilos["Normal"], fontSize=8,
                       textColor=colors.HexColor("#90A4AE"), alignment=1)
    ))

    doc.build(historia)

    return json.dumps({
        "estado": "✅ PDF exportado exitosamente",
        "archivo": nombre_pdf,
        "ruta_completa": ruta_pdf,
        "paginas": "~" + str(max(1, len(contenido) // 3000)),
    }, ensure_ascii=False)


# ─────────────────────────────────────────────────────────────────────────────
# Lista de todas las herramientas del agente
# ─────────────────────────────────────────────────────────────────────────────
TODAS_LAS_HERRAMIENTAS = [
    leer_datos_csv,
    analizar_tendencias,
    comparar_con_historico,
    generar_reporte,
    exportar_pdf,
]
