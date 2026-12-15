"""
desglose_alarma.py  -  Desglose exploratorio de la deteccion por instante en B0
=============================================================================
La deteccion por instante de la condicion nominal B0 (medida fijada en la
Seccion de criterios del informe) es baja. Este script la desglosa para
explicar por que, sin cambiar ninguna definicion ni ningun umbral:

  - por tipo de corrida (con y sin vaciado de la tolva);
  - por momento (durante la saturacion de la extraccion y en los 30 min
    siguientes);
  - por severidad de la perdida (NEES medio de 60 s por tramos).

Es un analisis exploratorio, agregado tras la retroalimentacion de la
Sumativa 2; no reemplaza el resultado prerregistrado. Regenera el lote B0 con
las mismas semillas (no modifica resultados.json ni su manifiesto MD5) y
escribe resultados/desglose_alarma_b0.json.

Uso:  python3 desglose_alarma.py        (unos 20 s)
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

import experimentos as X
from estimador import FiltroKalman
from evaluador import _dilatar, diagnostico_alarma, media_movil_causal, nees, nis
from parametros import ParametrosExperimento, ParametrosProceso, ParametrosSensor, estimador_nominal
from sensor import medir_desde_eps

RES = Path(__file__).parent / "resultados"
TRAMOS_NEES = (5.0, 20.0, 100.0)
VENTANA_POST_S = 1800


def main():
    R = json.loads((RES / "resultados.json").read_text(encoding="utf-8"))["resultados"]
    AL = R["alarma_config"]
    pp, ps0, pexp = ParametrosProceso(), ParametrosSensor(), ParametrosExperimento()
    pexp = replace(pexp, M=R["M_usado"])
    pe = estimador_nominal(pp, ps0)
    q, dt, L = pexp.quemado, pp.dt, AL["L"]

    base = X.generar_lote(pp, pexp, "BASE", X.PRUEBA, pexp.M)
    Y = medir_desde_eps(base.V, base.D, base.eps, ps0, dt)
    kf = FiltroKalman(pe).filtrar(Y, base.U)
    NIS = nis(kf.nu, kf.S)
    NEES = nees(np.stack([base.V, base.E], axis=-1) - kf.x, kf.P)

    # Control: debe reproducir la deteccion por instante publicada
    d = diagnostico_alarma(NIS, NEES, q, L, AL["umbral"], AL["L_nees"], AL["umbral_nees"],
                           AL["separacion"])
    esperado = R["E2"]["alarma"]["deteccion_instantes_con_perdida"]
    assert abs(d["deteccion_instantes_con_perdida"] - esperado) < 1e-12, "no reproduce B0"

    alarma = media_movil_causal(NIS, L)[:, q:] > AL["umbral"]
    nees60 = media_movil_causal(NEES, AL["L_nees"])[:, q:]
    perdida = nees60 > AL["umbral_nees"]
    cubierta = _dilatar(alarma, 0, L)          # alarma en [k, k + L], como en la definicion
    con = (base.vacia > 0)[:, None]
    sat = ((base.Ecap - base.E) > 1e-12)[:, q:]
    post = _dilatar(sat, int(VENTANA_POST_S / dt), 0) & ~sat
    total = int(perdida.sum())

    def bloque(mask):
        m = perdida & mask
        n = int(m.sum())
        return {"fraccion_de_la_perdida": n / total,
                "deteccion_por_instante": float(cubierta[m].mean()) if n else None}

    out = {
        "nota": "Exploratorio, posterior a la Sumativa 2; no reemplaza el resultado prerregistrado.",
        "deteccion_por_instante_B0": d["deteccion_instantes_con_perdida"],
        "por_corrida": {"sin_vaciado": bloque(~con), "con_vaciado": bloque(con)},
        "por_momento": {"durante_saturacion": bloque(sat),
                        "30_min_despues_de_saturar": bloque(post & con),
                        "resto_corridas_con_vaciado": bloque(con & ~sat & ~post)},
        "por_severidad_nees60": {},
        "alarma_activa": {"con_vaciado": float(alarma[np.broadcast_to(con, alarma.shape)].mean()),
                          "sin_vaciado": float(alarma[np.broadcast_to(~con, alarma.shape)].mean()),
                          "durante_saturacion": float(alarma[sat].mean())},
        "nees60_mediana": {"durante_saturacion": float(np.median(nees60[sat])),
                           "sin_vaciado": float(np.median(nees60[np.broadcast_to(~con, nees60.shape)]))},
    }
    cortes = (AL["umbral_nees"],) + TRAMOS_NEES + (np.inf,)
    for lo, hi in zip(cortes[:-1], cortes[1:]):
        clave = f"{lo:.3g}-{hi:g}"
        out["por_severidad_nees60"][clave] = bloque((nees60 > lo) & (nees60 <= hi))
    (RES / "desglose_alarma_b0.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                                 encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
