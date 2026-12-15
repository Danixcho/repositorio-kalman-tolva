# Sumativa 3, frente 2: OE6 y OE7 (bloque B)

Hay cuatro scripts nuevos. Ninguno modifica el código ni los resultados de la Sumativa 2. Todos leen `resultados/resultados.json`, que genera `main.py`, y comprueban que reproducen sus cifras antes de escribir nada.

| Script | Qué hace | Salida |
|---|---|---|
| `restricciones.py` | Filtro con restricciones de estado (OE7). Proyecta la estimación sobre 0 ≤ V ≤ V_max y e ≤ V/Δt + u, con la métrica P⁻¹ (Simon y Chia, 2002) y el conjunto activo exacto. Tiene dos modos: proyectar solo la salida (principal) o realimentar la estimación proyectada | (módulo) |
| `oe7_restricciones.py` | Repite el lote de B0 con las mismas semillas y aplica tres variantes: solo V, V y e (principal), y V y e realimentada. Calcula F = (r_c − r_0)/(r_abl − r_0) en V y en e, en las 107 corridas con vaciado, con IC bootstrap. Como prueba de robustez, compara además con la regresión local recortada a las mismas restricciones | `resultados/oe7_restricciones.json` |
| `oe6_deteccion_niveles.py` | Repite el estudio completo (`experimentos.ejecutar`) y guarda, por corrida, la detección de la alarma en cada uno de los 35 niveles: B0 y los 34 de B1 a B5. Prueba si la alarma es informativa con Wilcoxon unilateral sobre detección − azar por corrida, y aplica Holm sobre las condiciones distintas, como en OE5 | `resultados/oe6_niveles.json` |
| `tablas_oe.py` | Genera las tablas LaTeX y los valores citados en el texto, en español e inglés | `resultados/tablas_b_es/` y `resultados/tablas_b_en/`: `tab_oe6_niveles.tex`, `tab_oe7.tex` y `valores_oe.tex` |

## Uso

```
python3 main.py                    # solo si resultados/resultados.json no existe
python3 oe7_restricciones.py       # unos 15 s
python3 oe6_deteccion_niveles.py   # alrededor de 1 min
python3 tablas_oe.py
```

## Comprobaciones al ejecutar

- `oe7_restricciones.py` exige que r_0 y r_abl coincidan con `resultados.json`, con diferencia < 10⁻¹²:
  - r_0: −16,37 % en V y −0,60 % en e;
  - r_abl: +9,35 % en V y +8,07 % en e.
- `oe6_deteccion_niveles.py` exige que las 35 filas reproduzcan las de `resultados.json`: detección, falsas alarmas, pérdida, NIS y RMSE.

## Resultados principales (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1)

- **OE7, variante principal (V y e, solo la salida), en las 107 corridas con vaciado:**
  - Frente a la regresión local, reduce el error +13,5 % en V y +12,6 % en e.
  - Fracción recuperada: F_V = 1,16 [1,09; 1,25] y F_e = 1,52 [1,39; 1,67].
  - Sin costo en las 193 corridas sin vaciado: la proyección nunca actúa ahí.
  - Frente a la regresión local recortada a las mismas restricciones: −8,6 % en V y −29,7 % en e.
- **OE6:**
  - Familia de 27 pruebas. Seis condiciones no se pueden probar, porque la pérdida cubre casi todos los instantes.
  - 26 son significativas con Holm. La excepción es atípicos con p = 5 %.


## Verificación de cierre (15 de diciembre)

`verificacion_cierre_s3.py` reproduce, con las mismas semillas que `main.py`, los
análisis posteriores que el informe final y el artículo declaran como tales, y escribe
`resultados/verificacion_cierre_s3.json`:

1. Filtro ideal (proceso = modelo del filtro): con la referencia de pérdida
   preespecificada, el 25,1 % de sus instantes cuenta como pérdida; el percentil 99 del
   NEES medio de 60 s es 7,51 (referencia calibrada).
2. B0 con la referencia calibrada: pérdida en el 7,5 % de los instantes, detección por
   instante de 69,6 % y 1,06 % de falsas alarmas. Línea de azar de la detección por
   corrida: 35,1 % a 600 s y 5,2 % a 60 s, frente a 90,7 % y 78,5 % de los vaciados.
3. OE7 frente a la regresión local recortada, en las 107 corridas con vaciado: recorte
   secuencial de la salida, −8,6 % en V y +3,3 % en e; volumen realimentado y tasa
   saturada, +40,5 % en V y +59,0 % en e (NEES 3,19). Lote independiente con semilla
   maestra 2027: +40,1 % y +58,3 %.
4. Estadística descriptiva de B0, RMSE, MAE y sesgo de cada estimador, y tiempos.

Tarda unos 8 s.
