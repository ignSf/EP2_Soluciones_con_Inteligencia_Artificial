"""
main.py — Punto de entrada del Agente de Análisis de Datos (IE1, IE2, IE5, IE6)

Construye el agente ReAct con LangChain, integra todas las herramientas,
la memoria y el retriever semántico. Expone una interfaz de chat interactiva
y una función de análisis programático.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate
from agent.tools import TODAS_LAS_HERRAMIENTAS
from agent.memory import MemoriaAgente

# Cargar variables de entorno
load_dotenv()


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT DEL AGENTE — Esquema de planificación (IE5)
# ─────────────────────────────────────────────────────────────────────────────
PROMPT_AGENTE = PromptTemplate.from_template("""
Eres un agente especializado en análisis de datos organizacionales.
Tu objetivo es ayudar a detectar tendencias, anomalías y generar reportes
ejecutivos con base en métricas de negocio.

## Historial de conversación
{chat_history}

## Protocolo de planificación (sigue este orden de prioridad):
1. ENTENDER: Clarifica qué archivo o métrica se desea analizar.
2. LEER: Usa `leer_datos_csv` para obtener el resumen del archivo.
3. ANALIZAR: Usa `analizar_tendencias` para detectar patrones y anomalías.
4. COMPARAR: Usa `comparar_con_historico` para contextualizar con el pasado.
5. DECIDIR: Si hay anomalías críticas (>2σ), prioriza alertar antes de reportar.
6. REPORTAR: Usa `generar_reporte` con el análisis completo.
7. EXPORTAR: Si el usuario lo pide, usa `exportar_pdf` con los gráficos.

## Reglas de toma de decisiones (IE6):
- Si la variación es >15%: ALERTA CRÍTICA — mencionar primero.
- Si hay >2 anomalías: recomendar revisión manual urgente.
- Si no hay datos históricos: indicar limitación y continuar con análisis actual.
- Si el archivo no existe: listar los disponibles y pedir al usuario que elija.

## Herramientas disponibles:
{tools}

Nombres de herramientas: {tool_names}

## Formato de respuesta:
Pregunta: {{input}}
Pensamiento: (razona antes de actuar)
Acción: (nombre exacto de la herramienta)
Entrada de Acción: (parámetro en texto plano)
Observación: (resultado de la herramienta)
... (repite Pensamiento/Acción/Observación según sea necesario)
Pensamiento: Ya tengo suficiente información para responder.
Respuesta Final: (respuesta clara y técnica para el usuario)

Comienza:
Pregunta: {input}
Pensamiento: {agent_scratchpad}
""")


# ─────────────────────────────────────────────────────────────────────────────
# Construcción del agente (IE2 — Framework LangChain)
# ─────────────────────────────────────────────────────────────────────────────
def crear_agente(memoria: MemoriaAgente) -> AgentExecutor:
    """
    Crea el agente ReAct con LangChain.
    - LLM: GPT-4o via GitHub Models API
    - Patrón: ReAct (Reasoning + Acting) — planifica antes de actuar
    - Herramientas: 5 tools configuradas (IE1)
    - Memoria: ConversationSummaryBufferMemory (IE3)
    """
    llm = ChatOpenAI(
        base_url=os.getenv("OPENAI_BASE_URL", "https://models.inference.ai.azure.com"),
        api_key=os.getenv("GITHUB_TOKEN"),
        model="gpt-4o",
        temperature=0.3,
        max_tokens=2048,
    )

    agente_react = create_react_agent(
        llm=llm,
        tools=TODAS_LAS_HERRAMIENTAS,
        prompt=PROMPT_AGENTE,
    )

    ejecutor = AgentExecutor(
        agent=agente_react,
        tools=TODAS_LAS_HERRAMIENTAS,
        verbose=True,
        max_iterations=8,
        handle_parsing_errors=True,
        return_intermediate_steps=False,
    )
    return ejecutor


# ─────────────────────────────────────────────────────────────────────────────
# Función de análisis programático (para notebooks y tests)
# ─────────────────────────────────────────────────────────────────────────────
def analizar(consulta: str, agente_executor: AgentExecutor,
             memoria: MemoriaAgente) -> str:
    """
    Ejecuta una consulta en el agente y guarda el intercambio en memoria.

    Args:
        consulta:        Pregunta o instrucción para el agente.
        agente_executor: Ejecutor del agente creado con crear_agente().
        memoria:         Instancia de MemoriaAgente para persistencia.
    Returns:
        Respuesta del agente como string.
    """
    print(f"\n{'='*60}")
    print(f"📊 AGENTE DE ANÁLISIS DE DATOS")
    print(f"{'='*60}")
    print(f"Consulta: {consulta}\n")

    try:
        mem_vars = memoria.obtener_variables()
        resultado = agente_executor.invoke({
            "input": consulta,
            "chat_history": mem_vars.get("chat_history", ""),
        })
        respuesta = resultado.get("output", "Sin respuesta.")
    except Exception as e:
        respuesta = f"❌ Error durante la ejecución: {e}"

    memoria.guardar_intercambio(consulta, respuesta)
    print(f"\n{'─'*60}")
    print(f"✅ Respuesta Final:\n{respuesta}")
    print(f"{'─'*60}\n")
    return respuesta


# ─────────────────────────────────────────────────────────────────────────────
# Interfaz interactiva de chat
# ─────────────────────────────────────────────────────────────────────────────
def chat_interactivo():
    """Ejecuta el agente en modo conversacional interactivo."""
    print("\n" + "="*60)
    print("  🤖 AGENTE DE ANÁLISIS DE DATOS — ISY0101 EP2")
    print("="*60)
    print("Comandos especiales:")
    print("  'salir'    — Termina la sesión")
    print("  'memoria'  — Muestra el resumen de la conversación")
    print("  'sesiones' — Lista sesiones anteriores")
    print("="*60 + "\n")

    memoria = MemoriaAgente()
    agente = crear_agente(memoria)

    sesiones_prev = memoria.listar_sesiones_anteriores()
    if sesiones_prev:
        print(f"📚 Sesiones previas encontradas: {len(sesiones_prev)}")
        for s in sesiones_prev:
            print(f"   • {s['sesion_id']} ({s['intercambios']} intercambios)")
        print()

    while True:
        try:
            entrada = input("👤 Tú: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n🛑 Sesión terminada por el usuario.")
            break

        if not entrada:
            continue
        if entrada.lower() == "salir":
            print("👋 Hasta luego. El log de sesión fue guardado.")
            break
        if entrada.lower() == "memoria":
            print(f"\n📝 Resumen de memoria:\n{memoria.obtener_resumen()}\n")
            continue
        if entrada.lower() == "sesiones":
            sesiones = memoria.listar_sesiones_anteriores()
            print(f"\n📚 Últimas sesiones: {sesiones}\n")
            continue

        analizar(entrada, agente, memoria)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    chat_interactivo()
