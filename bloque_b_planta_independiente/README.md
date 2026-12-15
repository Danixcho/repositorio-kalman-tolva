# Bloque B: evaluación con una planta independiente del filtro (`estimacion_tolva`)

Módulo de software para la estimación de estados en la tolva de alimentación de un
chancador primario, evaluado mediante simulación Monte Carlo con una planta simulada
distinta del modelo del filtro. Corresponde a las condiciones B0 a B5 y al objetivo
OE5 del informe de la Sumativa 2 (Sección 14.12), y al avance de OE6.

**Alcance.** Todo lo que produce este paquete proviene de simulación. Ningún parámetro
fue medido en una planta: son supuestos de diseño declarados en `parametros.py` y en la
Sección 10 del informe. Los resultados no constituyen evidencia de desempeño industrial.

## Estructura

| Archivo | Capa | Qué hace |
|---|---|---|
| `parametros.py` | — | Parámetros del proceso, del sensor, del estimador y del protocolo, en grupos separados que no se mezclan. |
| `simulador.py` | 1. Proceso | Genera la trayectoria verdadera: balance de masa con límites físicos (tolva vacía y llena), capacidad de extracción Ornstein-Uhlenbeck, llegadas de camiones gamma y atoros (extracción detenida). Con `saturacion=False` (solo para la ablación E2c) la extracción no se satura: es un contrafactual físicamente imposible. |
| `sensor.py` | 2. Sensor | Convierte el volumen verdadero en medición: ruido blanco, coloreado AR(1), intensificado en descargas, deriva, atípicos y área variable de la tolva. |
| `estimador.py` | 3. Estimador | Filtro de Kalman lineal de dos estados (volumen y tasa de extracción) con actualización de Joseph. |
| `referencias.py` | 3. Estimador | Estimadores sin modelo dinámico: media móvil, regresión local y diferencias finitas. La regresión local y las diferencias finitas usan la descarga conocida; la media móvil no. |
| `evaluador.py` | 4. Evaluación | RMSE, MAE, NEES, NIS, autocorrelación, bootstrap, prueba de Wilcoxon y alarma con el NIS (conteo de falsas alarmas, detección y retardo). |
| `verificacion.py` | 4. Evaluación | Experimento EV: ocho pruebas de que la implementación cumple la teoría, y una estimación de cuántas veces los criterios de banda D y E fallarían con un filtro exactamente consistente. |
| `experimentos.py` | 4. Evaluación | Protocolo de las condiciones B0 a B5 (internamente, los experimentos E1 a E4, el filtro calibrado E2b y la ablación de la saturación E2c, más atoros y área variable), piloto del número de corridas, calibración del umbral de la alarma, semillas y números aleatorios comunes. |
| `visualizacion.py` | 5. Visualización | Figuras en español (informe) y en inglés (artículo). |
| `main.py` | — | Orquestador: verifica, ejecuta, guarda, grafica y escribe el manifiesto MD5. |
| `figuras.py` | — | Regenera las figuras desde los resultados guardados, sin volver a simular. |
| `tablas.py` | — | Tablas LaTeX del prototipo de octubre (experimentos E1 a E4). |
| `tablas_b.py` | — | Tablas, cifras (`valores_b.tex`) y figura de reducciones de las condiciones B0 a B5 del informe de la Sumativa 2, con el ajuste de Holm de las pruebas de Wilcoxon y la tabla de la alarma por mecanismo. |
| `verificar_reproducibilidad.py` | — | Ejecuta el estudio dos veces y compara las sumas MD5. |
| `desglose_alarma.py` | — | Desglose exploratorio de la detección por instante en B0 (por vaciado, momento y severidad), agregado tras la retroalimentación de la Sumativa 2. Regenera el lote B0 con las mismas semillas y no modifica `resultados.json`. |

## Ejecución

Requiere Python 3.12 o superior (lo exigen las versiones de NumPy y SciPy fijadas en
`requirements.txt`). Versiones con que se generaron los resultados de la
Sumativa 2 (ver `resultados/entorno.json`): NumPy 2.5.3, SciPy 1.18.1,
Matplotlib 3.11.2.

```bash
pip install -r requirements.txt
python3 main.py                        # estudio completo, ~1 min
python3 tablas_b.py                    # tablas y figura de B0 a B5 (Sumativa 2)
python3 verificar_reproducibilidad.py  # dos ejecuciones y comparación MD5
python3 desglose_alarma.py             # desglose exploratorio de la detección en B0
```

`main.py` se detiene sin ejecutar los experimentos si alguna prueba de verificación falla.

## Salidas (`resultados/`)

| Archivo | Contenido |
|---|---|
| `resultados.json` | Parámetros, verificación y todos los resultados numéricos. |
| `series.json` | Series temporales para las figuras. |
| `manifiesto_md5.txt` | Sumas MD5 de los dos archivos anteriores. |
| `entorno.json` | Versiones de software y plataforma (fuera del manifiesto). |
| `rendimiento.json` | Tiempo de cómputo por paso (fuera del manifiesto: varía entre ejecuciones). |
| `figuras_es/`, `figuras_en/` | Figuras en PDF y PNG. |
| `tablas_b_es/`, `tablas_b_en/` | Tablas LaTeX y cifras del informe y del artículo (generadas por `tablas_b.py`). |
| `desglose_alarma_b0.json` | Desglose exploratorio de la detección en B0 (generado por `desglose_alarma.py`; fuera del manifiesto). |

## Reproducibilidad

Toda la aleatoriedad deriva de la semilla maestra 2026 mediante
`numpy.random.SeedSequence`, con claves (experimento, fase, corrida, flujo). Las corridas
de calibración de las líneas base usan semillas distintas de las de prueba. Con las
versiones indicadas, `verificar_reproducibilidad.py` produjo salidas idénticas byte a
byte. Con otras versiones de NumPy o SciPy pueden cambiar los últimos decimales; las
conclusiones no deberían cambiar, pero eso se comprueba ejecutando, no suponiendo.

Manifiesto de la ejecución reportada en el informe de la Sumativa 2:

```
04407f4acce0c57e11d60d5aca6d9e46  resultados.json
4bce9929c0ed42a519d218077b77303a  series.json
```

(La ejecución de octubre de 2026, con 100 corridas y sin los tres últimos
mecanismos, tenía `0f0f42a2…` y `9137ea8b…`.)

## Historial

- **Noviembre de 2026 (Sumativa 2).** Se agregaron los tres mecanismos que faltaban
  (atípicos en el sensor, atoros en el proceso y área variable de la tolva), cada
  uno con un flujo aleatorio propio para conservar los números aleatorios comunes;
  el número de corridas por condición se fija ahora con un piloto sobre las
  corridas de calibración (`experimentos.tamano_muestral`, resultado: 300); el
  umbral de la alarma con el NIS se calibra antes de las corridas de prueba
  (`experimentos.calibrar_alarma`), y cada condición registra la alarma con el
  conteo de falsas alarmas definido de antemano (`evaluador.diagnostico_alarma`).
  Los resultados de los experimentos anteriores se reorganizan en las condiciones
  B0 a B5 (`resultados["B"]`). La verificación da los mismos resultados que en
  octubre. Dos ejecuciones independientes produjeron salidas idénticas.

- **Octubre de 2026 (prototipo).** Planta independiente con seis de los nueve
  mecanismos, verificación con ocho pruebas como compuerta y experimentos E1 a E4
  con 100 corridas por condición. Incluye la estimación de la tasa de fallas de los
  criterios D y E (`verificacion.analisis_criterio_bandas`).
