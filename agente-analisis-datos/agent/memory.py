"""
memory.py — Gestión de Memoria del Agente (IE3)

Implementa dos niveles de memoria:
  - Corto plazo: buffer de mensajes en RAM (ventana de N mensajes recientes)
  - Largo plazo:  log JSON persistente en outputs/sesiones/ entre sesiones
"""

import os
import json
from datetime import datetime
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.chat_history import InMemoryChatMessageHistory


# ─────────────────────────────────────────────────────────────────────────────
# Clase principal de memoria
# ─────────────────────────────────────────────────────────────────────────────
class MemoriaAgente:
    """
    Gestiona la memoria del agente de análisis de datos.

    Estrategia de memoria de CORTO PLAZO:
        Mantiene un buffer de los últimos `max_mensajes` pares usuario-agente.
        Esto garantiza que el agente recuerde el contexto reciente de la sesión
        sin sobrecargar el contexto del LLM.

    Estrategia de memoria de LARGO PLAZO:
        Persiste cada intercambio en un archivo JSON por sesión en disco.
        Permite recuperar conversaciones anteriores y construir continuidad
        entre sesiones distintas (memoria episódica).
    """

    def __init__(self, max_mensajes: int = 10):
        self.max_mensajes = max_mensajes
        self._buffer: list[dict] = []          # buffer de corto plazo
        self._historial = InMemoryChatMessageHistory()  # mensajes LangChain
        self.sesion_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = os.path.join(
            os.path.dirname(__file__), "..", "outputs", "sesiones"
        )
        os.makedirs(self.log_dir, exist_ok=True)
        self.log_path = os.path.join(self.log_dir, f"sesion_{self.sesion_id}.json")
        self._log = []
        print(f"📝 Memoria iniciada | Sesión: {self.sesion_id}")

    # ── Guardar intercambio ────────────────────────────────────────────────
    def guardar_intercambio(self, humano: str, agente: str) -> None:
        """
        Registra un par (humano, agente) en el buffer de corto plazo
        y persiste en el log de largo plazo en disco.
        """
        # Buffer de corto plazo — mantiene solo los últimos N mensajes
        self._buffer.append({"humano": humano, "agente": agente})
        if len(self._buffer) > self.max_mensajes:
            self._buffer.pop(0)

        # Historial LangChain para uso en prompts
        self._historial.add_user_message(humano)
        self._historial.add_ai_message(agente)

        # Log de largo plazo en disco
        self._log.append({
            "timestamp": datetime.now().isoformat(),
            "humano": humano,
            "agente": agente[:500] + "..." if len(agente) > 500 else agente,
        })
        self._persistir_log()

    # ── Acceso al historial ────────────────────────────────────────────────
    def obtener_historial(self) -> list:
        """Retorna la lista de mensajes LangChain en memoria."""
        return self._historial.messages

    def obtener_buffer_formateado(self) -> str:
        """
        Retorna el buffer de corto plazo como texto formateado
        para incluir en el prompt del agente.
        """
        if not self._buffer:
            return "Sin historial previo."
        lineas = []
        for item in self._buffer[-5:]:           # últimos 5 intercambios
            lineas.append(f"Usuario: {item['humano']}")
            lineas.append(f"Agente: {item['agente'][:200]}...")
        return "\n".join(lineas)

    def obtener_variables(self) -> dict:
        """
        Retorna el diccionario de variables de memoria para inyectar
        al prompt del agente ReAct.
        """
        return {"chat_history": self.obtener_buffer_formateado()}

    # ── Compatible con AgentExecutor (memory interface) ────────────────────
    @property
    def memoria(self):
        """Propiedad para compatibilidad con AgentExecutor de LangChain."""
        return self

    def save_context(self, inputs: dict, outputs: dict) -> None:
        """Interfaz compatible con LangChain memory."""
        self.guardar_intercambio(
            inputs.get("input", ""),
            outputs.get("output", "")
        )

    def load_memory_variables(self, inputs: dict) -> dict:
        """Interfaz compatible con LangChain memory."""
        return self.obtener_variables()

    def clear(self) -> None:
        """Reinicia el buffer de corto plazo."""
        self._buffer.clear()
        self._historial.clear()
        print("🧹 Memoria de corto plazo limpiada.")

    # ── Persistencia en disco ──────────────────────────────────────────────
    def _persistir_log(self) -> None:
        """Guarda el log de sesión en disco (memoria de largo plazo)."""
        with open(self.log_path, "w", encoding="utf-8") as f:
            json.dump({
                "sesion_id": self.sesion_id,
                "total_intercambios": len(self._log),
                "intercambios": self._log,
            }, f, ensure_ascii=False, indent=2)

    def listar_sesiones_anteriores(self) -> list:
        """Lista las últimas 5 sesiones persistidas en disco."""
        if not os.path.exists(self.log_dir):
            return []
        archivos = sorted(
            [f for f in os.listdir(self.log_dir) if f.endswith(".json")],
            reverse=True
        )
        sesiones = []
        for archivo in archivos[:5]:
            ruta = os.path.join(self.log_dir, archivo)
            with open(ruta, "r", encoding="utf-8") as f:
                data = json.load(f)
            sesiones.append({
                "sesion_id": data.get("sesion_id"),
                "intercambios": data.get("total_intercambios", 0),
            })
        return sesiones

    def __repr__(self) -> str:
        return (f"MemoriaAgente(sesion={self.sesion_id}, "
                f"buffer={len(self._buffer)}/{self.max_mensajes})")
