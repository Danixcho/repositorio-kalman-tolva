# Módulo de estimación de estados con filtro de Kalman para la tolva de un chancador primario

Código y resultados del Proyecto de Título de Ingeniería Civil Informática
(Universidad Andrés Bello, 2026). El módulo estima el volumen de mineral en la tolva
de alimentación de un chancador primario y su tasa de extracción a partir de una
medición de nivel ruidosa, como capa de consistencia de datos de un gemelo digital
conceptual. Se evalúa mediante simulación Monte Carlo.

**Autor:** Daniel Alejandro Prado Correa
**Asignatura:** Proyecto de Título – Proyecto de Investigación (ACIF1122)
**Docente guía:** Omar Iván Salinas Silva

> **Alcance.** Todo lo que contiene este repositorio proviene de simulación. Ningún
> parámetro fue medido en una planta: son supuestos de diseño declarados en el código y
> en el informe. Los resultados no constituyen evidencia de desempeño industrial.

## Qué hay en el repositorio

La evaluación tiene dos bloques, que responden a preguntas distintas:

| Carpeta | Pregunta | Planta simulada | Corridas |
|---|---|---|---|
| [`bloque_a_anteproyecto/`](bloque_a_anteproyecto/) | ¿La implementación del filtro es correcta? | La misma que supone el filtro (el filtro es óptimo por construcción) | 50 × 1000 s |
| [`bloque_b_planta_independiente/`](bloque_b_planta_independiente/) | ¿Cuánto reduce el error frente a alternativas que usan la misma información, y qué pasa cuando sus supuestos no se cumplen? | Distinta de la del filtro, con nueve mecanismos de discrepancia (condiciones B0 a B5) | 300 × 3600 s por condición |

```
repositorio-kalman-tolva/
├── README.md                        este archivo
├── LICENSE                          licencia MIT
├── CITATION.cff                     cómo citar el repositorio
├── requirements.txt                 versiones fijadas de NumPy, SciPy y Matplotlib
├── bloque_a_anteproyecto/           filtro con estado [V, dV/dt]; código del anteproyecto
│   ├── README.md                    estructura, ejecución y salidas del bloque A
│   ├── nucleo_kalman.py             filtro de Kalman lineal discreto (forma de Joseph)
│   ├── modelo_tolva.py              modelo de la tolva y del sensor
│   ├── main.py ...                  experimento, auditoría, re-ejecución con límites
│   └── resultados/                  JSON, registros CSV y figuras (es / en)
├── bloque_b_planta_independiente/   filtro con estado [V, e]; planta independiente
│   ├── README.md                    estructura, ejecución y salidas del bloque B
│   ├── simulador.py, sensor.py      planta y sensor, distintos del modelo del filtro
│   ├── estimador.py, referencias.py filtro y líneas base (regresión local, media móvil)
│   ├── experimentos.py ...          protocolo, verificación, evaluación y alarma
│   └── resultados/                  JSON, manifiesto MD5, figuras y tablas (es / en)
└── planificacion/
    ├── tareas_f1_s07.csv            tareas T01 a T28 (Sumativa 2, semana 7)
    └── tareas_f1_s08.csv            tareas T01 a T30 con prioridad y dependencias (semana 8)
```

Cada bloque tiene su propio README con la descripción de cada archivo.

## Requisitos

Python 3.12 o superior. Los resultados se generaron con Python 3.13, NumPy 2.5.3,
SciPy 1.18.1 y Matplotlib 3.11.2 (ver `resultados/entorno.json` de cada bloque).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux o macOS
pip install -r requirements.txt
```

## Cómo reproducir los resultados

Bloque A (unos 45 s):

```bash
cd bloque_a_anteproyecto
python main.py                 # experimento: MSE, inferencia y sensibilidad
python auditoria.py            # verificación contra cinco propiedades teóricas
python reejecucion_limites.py  # re-ejecución con los límites físicos de la tolva
```

Bloque B (alrededor de 1 min; la verificación de reproducibilidad tarda el doble):

```bash
cd bloque_b_planta_independiente
python main.py                        # verificación, experimentos B0 a B5, figuras y manifiesto MD5
python tablas_b.py                    # tablas y cifras del informe y del artículo
python verificar_reproducibilidad.py  # dos ejecuciones independientes y comparación MD5
python desglose_alarma.py             # desglose exploratorio de la detección en B0 (unos 20 s)
python oe7_restricciones.py           # OE7: filtro con restricciones de estado (unos 15 s)
python oe6_deteccion_niveles.py       # OE6: detección en los 34 niveles, con Holm (alrededor de 1 min)
python tablas_oe.py                   # tablas y valores de OE6 y OE7
python verificacion_cierre_s3.py      # verificación de cierre de la Sumativa 3 (unos 8 s)
```

En el bloque B, `main.py` ejecuta primero ocho pruebas de verificación del filtro y se
detiene sin ejecutar los experimentos si alguna falla. Toda la aleatoriedad deriva de
semillas fijas (42 en el bloque A; 2026 en el bloque B, mediante
`numpy.random.SeedSequence` con números aleatorios comunes entre condiciones), de modo
que cada ejecución produce los mismos números. Las sumas MD5 de la ejecución informada
están en `bloque_b_planta_independiente/resultados/manifiesto_md5.txt`.

## Resultados principales

**Bloque A** (el filtro conoce el modelo; verifica la implementación):

| Comparación | Resultado |
|---|---|
| MSE del volumen frente a la lectura cruda | −89,57 % (IC 95 %: −89,05 a −90,05 %) |
| RMSE de la tasa frente a diferencias finitas | −98,2 % |
| Re-ejecución con límites físicos (0 a 450 m³), MSE del volumen frente a la lectura cruda | −53,5 % (IC 95 %: −37,6 a −67,9 %); 22 de 50 corridas vacían la tolva |

**Bloque B** (planta independiente; 300 corridas de una hora por condición). Reducción
del RMSE del filtro frente a la regresión local, que usa la misma información (valores
positivos: el filtro tiene menor error; IC 95 % bootstrap pareado):

| Corridas de la condición nominal B0 | Volumen | Tasa de extracción | NEES medio (esperado: 2) |
|---|---|---|---|
| Todas (300) | −3,2 % [−5,3; −0,8] | +2,2 % [+1,5; +2,9] | 14,0 |
| Sin vaciado de la tolva (193) | +10,4 % [+9,8; +10,9] | +8,6 % [+8,1; +9,1] | 1,95 |
| Con vaciado de la tolva (107) | −16,4 % [−18,8; −13,6] | −0,6 % [−1,2; +0,1] | 35,8 |
| Con vaciado, planta sin saturación (ablación) | +9,3 % [+8,6; +10,1] | +8,1 % [+7,4; +8,7] | 1,96 |

- Frente a la lectura cruda, el filtro reduce el RMSE del volumen en 74,4 %, y frente
  a las diferencias finitas, el de la tasa en 99,4 %.
- Con atoros (extracción detenida), el filtro pierde entre 24 y 30 % en el volumen
  frente a la regresión local. Con ruido coloreado, ruido mayor en las descargas y
  atípicos, su ventaja aumenta.
- Alarma con el NIS (umbral y forma de contar fijados antes de ejecutar): 0,93 % de
  falsas alarmas por instante [0,78; 1,09] (meta ≤ 1 %) y 2,1 episodios falsos
  por hora. Su medida principal, la detección por instante, es baja: la alarma
  cubre el 23,5 % de los instantes con pérdida de consistencia. Como complemento,
  marca el comienzo del vaciado en el 91 % de las corridas (retardo mediano de 29 s)
  y de todos los atoros (30 s). No detecta la deriva del sensor. El NIS señala el
  comienzo de la pérdida, pero no su duración (desglose exploratorio en
  `desglose_alarma.py`).

La interpretación de estos resultados está en el informe de la Sumativa 2
(secciones de resultados y de discusión).

## Sumativa 3 (diciembre de 2026): OE6, OE7 y verificación de cierre

- **OE6, detección con el NIS.** La alarma, fijada antes de ejecutar, tiene 0,93 % de
  falsas alarmas en B0 y cubre el 23,5 % de los instantes con pérdida (resultado
  preespecificado). La verificación de cierre mostró que la referencia de pérdida (NEES
  medio de 60 s sobre χ²₀,₉₉(120)/60) supone valores independientes, pero el error está
  autocorrelacionado (0,98): en un filtro ideal marca el 25,1 % de los instantes. Con la
  referencia calibrada en ese filtro ideal (percentil 99 = 7,51), la detección por
  instante en B0 es de 69,6 %, con 1,06 % de falsas alarmas. El inicio del vaciado se
  marca en el 78,5 % de los casos dentro de 60 s, frente a 5,2 % por azar.
- **OE7, filtro con restricciones.** La proyección preespecificada (ponderada por P⁻¹)
  recupera la pérdida frente a la regresión local, pero no frente a una regresión local
  recortada a los mismos límites (−8,6 % en V y −29,7 % en e). Realimentar el volumen
  recortado a [0, V_max] y saturar la tasa en la salida supera a esa regresión en 40,5 %
  en V y 59,0 % en e, con NEES de 3,2; confirmado con la semilla maestra 2027 (40,1 % y
  58,3 %). Es una variante exploratoria, definida después de ver los resultados.
- Todo lo anterior lo reproduce `bloque_b_planta_independiente/verificacion_cierre_s3.py`,
  que escribe `resultados/verificacion_cierre_s3.json`. Ver también
  `bloque_b_planta_independiente/LEEME_S3.md`.
- La planificación actualizada al 15 de diciembre está en `planificacion/tareas_f2_s13.csv`.

## Uso de inteligencia artificial

El código se desarrolló con la asistencia de Claude (Anthropic), que se usó para
implementar, depurar y documentar la simulación, el filtro, las líneas base y los
análisis estadísticos, como se declara en el informe. La herramienta no generó datos:
todos los resultados provienen de la ejecución de este código con semilla fija. La
implementación se verifica contra la teoría (cinco propiedades en el bloque A y ocho
pruebas en el bloque B) y la reproducibilidad se comprueba con dos ejecuciones
independientes y sumas MD5. Las decisiones de diseño, la interpretación de los
resultados y la responsabilidad por el contenido son del autor.

## Licencia y cita

Código bajo licencia MIT (ver [`LICENSE`](LICENSE)). Para citar el repositorio, ver
[`CITATION.cff`](CITATION.cff).
