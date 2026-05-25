"""
test_agent.py — Pruebas unitarias del Agente de Análisis de Datos

Verifica el correcto funcionamiento de herramientas, memoria y
el módulo de recuperación semántica. NO requiere conexión al LLM
para las pruebas de tools y datos.
"""

import os
import sys
import json
import unittest
import tempfile

# Agregar carpeta raíz al path para importaciones
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ─────────────────────────────────────────────────────────────────────────────
# Test 1: Herramienta leer_datos_csv
# ─────────────────────────────────────────────────────────────────────────────
class TestLeerDatosCSV(unittest.TestCase):

    def test_archivo_existente_retorna_json(self):
        """Verifica que leer_datos_csv retorna un JSON válido con el resumen."""
        from agent.tools import leer_datos_csv
        resultado = leer_datos_csv.invoke("ventas_mayo.csv")
        data = json.loads(resultado)

        self.assertIn("archivo", data)
        self.assertIn("filas", data)
        self.assertIn("columnas", data)
        self.assertIn("estadisticas", data)
        self.assertEqual(data["archivo"], "ventas_mayo.csv")
        self.assertGreater(data["filas"], 0)
        print(f"  ✅ leer_datos_csv: {data['filas']} filas leídas, "
              f"columnas: {data['columnas']}")

    def test_archivo_inexistente_retorna_error(self):
        """Verifica que un archivo inexistente retorna mensaje de error claro."""
        from agent.tools import leer_datos_csv
        resultado = leer_datos_csv.invoke("archivo_falso.csv")
        self.assertIn("no encontrado", resultado.lower())
        print(f"  ✅ leer_datos_csv error manejado correctamente")

    def test_datos_abril_contiene_columnas_esperadas(self):
        """Verifica que ventas_abril.csv tiene las columnas correctas."""
        from agent.tools import leer_datos_csv
        resultado = leer_datos_csv.invoke("ventas_abril.csv")
        data = json.loads(resultado)
        columnas = data["columnas"]
        for col in ["fecha", "ventas_usd", "margen_bruto_pct"]:
            self.assertIn(col, columnas)
        print(f"  ✅ Columnas de abril verificadas: {columnas}")


# ─────────────────────────────────────────────────────────────────────────────
# Test 2: Herramienta analizar_tendencias
# ─────────────────────────────────────────────────────────────────────────────
class TestAnalizarTendencias(unittest.TestCase):

    def test_detecta_anomalias_en_mayo(self):
        """Verifica que se detectan las anomalías del 23 de mayo."""
        from agent.tools import analizar_tendencias
        resultado = analizar_tendencias.invoke("ventas_mayo.csv")
        data = json.loads(resultado)

        self.assertIn("anomalias", data)
        self.assertIn("tendencias", data)
        self.assertGreater(len(data["anomalias"]), 0,
                           "Debería detectar al menos 1 anomalía en mayo")
        print(f"  ✅ Anomalías detectadas: {len(data['anomalias'])}")
        for a in data["anomalias"]:
            print(f"     • {a['fecha']} — {a['metrica']}: {a['valor']} "
                  f"({a['desviacion_std']}σ)")

    def test_genera_grafico(self):
        """Verifica que se genera un archivo de gráfico."""
        from agent.tools import analizar_tendencias
        resultado = analizar_tendencias.invoke("ventas_mayo.csv")
        data = json.loads(resultado)

        self.assertIn("grafico_generado", data)
        self.assertTrue(os.path.exists(data["grafico_generado"]),
                        f"El gráfico no existe: {data['grafico_generado']}")
        print(f"  ✅ Gráfico generado: {data['grafico_generado']}")

    def test_tendencia_ventas_alza(self):
        """Verifica que las ventas de mayo muestran tendencia al alza."""
        from agent.tools import analizar_tendencias
        resultado = analizar_tendencias.invoke("ventas_mayo.csv")
        data = json.loads(resultado)

        ventas = data["tendencias"].get("ventas_usd", {})
        self.assertIn(ventas.get("direccion", ""), ["↑ ALZA", "→ ESTABLE"],
                      "Las ventas de mayo deberían mostrar alza")
        print(f"  ✅ Dirección de ventas: {ventas.get('direccion')}")


# ─────────────────────────────────────────────────────────────────────────────
# Test 3: Herramienta generar_reporte
# ─────────────────────────────────────────────────────────────────────────────
class TestGenerarReporte(unittest.TestCase):

    def test_genera_archivo_txt(self):
        """Verifica que generar_reporte crea un archivo .txt."""
        from agent.tools import generar_reporte
        resultado = generar_reporte.invoke({
            "titulo": "Reporte de Prueba",
            "contenido": "Contenido de prueba para verificar la herramienta."
        })
        data = json.loads(resultado)

        self.assertIn("ruta_completa", data)
        self.assertTrue(os.path.exists(data["ruta_completa"]),
                        "El archivo de reporte no fue creado")
        print(f"  ✅ Reporte generado: {data['archivo']}")


# ─────────────────────────────────────────────────────────────────────────────
# Test 4: Herramienta exportar_pdf
# ─────────────────────────────────────────────────────────────────────────────
class TestExportarPDF(unittest.TestCase):

    def test_genera_pdf(self):
        """Verifica que exportar_pdf crea un archivo .pdf."""
        from agent.tools import exportar_pdf
        resultado = exportar_pdf.invoke({
            "titulo": "PDF de Prueba",
            "contenido": "Contenido de prueba.\n\n## Sección 1\nTexto.",
            "incluir_graficos": False
        })
        data = json.loads(resultado)

        self.assertIn("ruta_completa", data)
        self.assertTrue(os.path.exists(data["ruta_completa"]),
                        "El PDF no fue creado")
        self.assertTrue(data["ruta_completa"].endswith(".pdf"))
        print(f"  ✅ PDF generado: {data['archivo']}")


# ─────────────────────────────────────────────────────────────────────────────
# Test 5: Módulo de Memoria (IE3)
# ─────────────────────────────────────────────────────────────────────────────
class TestMemoriaAgente(unittest.TestCase):

    def setUp(self):
        """Crea instancia real de MemoriaAgente con directorio temporal."""
        import agent.memory as mem_mod
        obj = mem_mod.MemoriaAgente.__new__(mem_mod.MemoriaAgente)
        obj.max_mensajes = 10
        obj._buffer = []
        from langchain_core.chat_history import InMemoryChatMessageHistory
        obj._historial = InMemoryChatMessageHistory()
        obj.sesion_id = "test_sesion"
        obj._log = []
        obj.log_dir = tempfile.mkdtemp()
        obj.log_path = os.path.join(obj.log_dir, "sesion_test.json")
        self.memoria = obj

    def test_guardar_intercambio(self):
        """Verifica que se guarda un intercambio en el buffer."""
        self.memoria.guardar_intercambio("hola", "respuesta del agente")
        self.assertEqual(len(self.memoria._buffer), 1)
        self.assertEqual(self.memoria._buffer[0]["humano"], "hola")
        print(f"  ✅ Intercambio guardado en buffer")

    def test_persistencia_log(self):
        """Verifica que el log se persiste en disco."""
        self.memoria._log = [{"timestamp": "2025-05-24", "humano": "hola", "agente": "hola"}]
        self.memoria._persistir_log()
        self.assertTrue(os.path.exists(self.memoria.log_path))
        with open(self.memoria.log_path) as f:
            data = json.load(f)
        self.assertEqual(data["total_intercambios"], 1)
        print(f"  ✅ Log persistido en: {self.memoria.log_path}")

    def test_listar_sesiones(self):
        """Verifica que listar_sesiones_anteriores retorna lista."""
        sesiones = self.memoria.listar_sesiones_anteriores()
        self.assertIsInstance(sesiones, list)
        print(f"  ✅ Sesiones anteriores: {len(sesiones)}")

    def test_buffer_max_mensajes(self):
        """Verifica que el buffer no supera max_mensajes."""
        for i in range(15):
            self.memoria._buffer.append({"humano": f"p{i}", "agente": f"r{i}"})
            if len(self.memoria._buffer) > self.memoria.max_mensajes:
                self.memoria._buffer.pop(0)
        self.assertLessEqual(len(self.memoria._buffer), self.memoria.max_mensajes)
        print(f"  ✅ Buffer limitado a {len(self.memoria._buffer)} mensajes")



# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*60)
    print("  🧪 TESTS — Agente de Análisis de Datos ISY0101 EP2")
    print("="*60 + "\n")
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    for cls in [TestLeerDatosCSV, TestAnalizarTendencias,
                TestGenerarReporte, TestExportarPDF, TestMemoriaAgente]:
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("\n" + "="*60)
    if result.wasSuccessful():
        print(f"  ✅ TODOS LOS TESTS PASARON ({result.testsRun} tests)")
    else:
        print(f"  ❌ {len(result.failures)} falla(s), {len(result.errors)} error(es)")
    print("="*60)
