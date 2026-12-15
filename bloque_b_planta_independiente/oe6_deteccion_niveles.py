"""
oe6_deteccion_niveles.py  -  OE6: deteccion de la alarma en todos los niveles
=============================================================================
Repite el estudio del bloque B (experimentos.ejecutar, mismas semillas que
main.py) y, en cada condicion y nivel, guarda por corrida, con el criterio de
alarma fijado antes de los experimentos (Seccion 13.8 del informe):

  det   fraccion de los instantes con perdida con alarma en [k, k + 60 s]
        (la medida principal de OE6, calculada por corrida);
  azar  la misma fraccion en los instantes sin perdida en +-60 s: lo que
        marcaria una alarma que no supiera nada de la perdida;
  fa    tasa de falsas alarmas por instante (instantes sin perdida);

y el retardo desde el inicio de cada vaciado (primer paso con la extraccion
saturada), con el horizonte de 600 s.

Prueba por nivel (agregada tras la retroalimentacion de la Sumativa 2, a pedido
del docente; no cambia el criterio, el umbral ni el conteo): la alarma es
informativa si es mas frecuente en los instantes con perdida que en los
instantes sin perdida de la misma corrida. Wilcoxon de rangos con signo,
unilateral, sobre det - azar por corrida (H1: mediana > 0), en las corridas que
tienen ambos tipos de instantes. La familia son las 33 condiciones distintas
(B0 y los niveles que no repiten B0), con el ajuste de Holm, como en OE5.

No modifica resultados.json: comprueba que reproduce sus filas y escribe
oe6_niveles.json.

Uso:  python3 oe6_deteccion_niveles.py [--salida DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

import experimentos as EX
from evaluador import _dilatar, media_movil_causal, nees, nis, retardo_deteccion
from main import guardar_json
from parametros import ParametrosExperimento, ParametrosProceso, ParametrosSensor

RAIZ = Path(__file__).parent
MIN_CORRIDAS = 10            # corridas con instantes con y sin perdida para probar
CAPTURAS: list[dict] = []
_fila_original = EX.fila_condicion


def _fila_con_captura(met, kf, lote, q, rng, B):
    """fila_condicion de experimentos.py, mas los valores por corrida de la alarma.
    No consume numeros aleatorios: los resultados de main.py no cambian."""
    F = _fila_original(met, kf, lote, q, rng, B)
    A = EX.ALARMA
    if A is None or "alarma" not in F:
        return F
    verdad = np.stack([lote.V, lote.E], axis=-1)
    NIS = nis(kf.nu, kf.S)
    NEES = nees(verdad - kf.x, kf.P)
    a = media_movil_causal(NIS, A["L"])[:, q:] > A["umbral"]
    p = media_movil_causal(NEES, A["L_nees"])[:, q:] > A["umbral_nees"]
    limpio = ~_dilatar(p, A["L"], A["L"])
    prox = _dilatar(a, 0, A["L"])
    n_p, n_l = p.sum(axis=1), limpio.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        det = np.where(n_p > 0, (prox & p).sum(axis=1) / n_p, np.nan)
        azar = np.where(n_l > 0, (prox & limpio).sum(axis=1) / n_l, np.nan)
        fa = np.where(n_l > 0, (a & limpio).sum(axis=1) / n_l, np.nan)
    sat = (lote.Ecap - lote.E) > 1e-12
    ini = np.array([float(np.flatnonzero(sat[m, q:])[0] + q) if sat[m, q:].any() else np.nan
                    for m in range(sat.shape[0])])
    CAPTURAS.append({
        "clave": _clave(F["alarma"]["deteccion_instantes_con_perdida"], F["alarma"]["falsas_alarmas_instantes"],
                        F["alarma"]["fraccion_instantes_con_perdida"], F["nis_medio"]),
        "det": det, "azar": azar, "fa": fa,
        "azar_agregado": float(prox[limpio].mean()) if limpio.any() else float("nan"),
        "retardo_vaciado": retardo_deteccion(NIS, A["L"], A["umbral"], ini, 600)})
    return F


def _sin_nan(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else x


def _clave(*xs):
    return tuple(_sin_nan(float(x)) if x is not None else None for x in xs)


def _repite_b0(f: dict) -> bool:
    """B1 con sigma_v = 10 y B2 con q_e x 1 repiten B0 (como en tablas_b.py)."""
    return (f["cond"] == "B1" and f["nivel"] == 10.0) or (f["cond"] == "B2" and f["nivel"] == 1.0)


def _holm(p: dict) -> dict:
    claves = sorted(p, key=lambda k: p[k])
    m, acum, out = len(claves), 0.0, {}
    for r, k in enumerate(claves):
        acum = max(acum, min(1.0, (m - r) * p[k]))
        out[k] = acum
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="OE6: deteccion de la alarma por nivel")
    ap.add_argument("--salida", type=Path, default=RAIZ / "resultados")
    args = ap.parse_args(argv)
    args.salida.mkdir(parents=True, exist_ok=True)

    EX.fila_condicion = _fila_con_captura
    pp, ps0, pexp = ParametrosProceso(), ParametrosSensor(), ParametrosExperimento()
    R, _ = EX.ejecutar(pp, ps0, pexp, log=print)
    filas = EX.resumen_condiciones(R)

    # Comprobacion: las filas reproducen las publicadas en resultados.json
    R0 = json.loads((RAIZ / "resultados" / "resultados.json").read_text(encoding="utf-8"))["resultados"]["B"]
    assert len(R0) == len(filas)
    for f, f0 in zip(filas, R0):
        assert (f["cond"], f["mecanismo"]) == (f0["cond"], f0["mecanismo"]) and str(f["nivel"]) == str(f0["nivel"])
        for k in ("deteccion", "falsas_alarmas", "perdida", "nis", "rmse_V_kf"):
            a, b = _sin_nan(f[k]), f0[k]
            assert (a is None and b is None) or abs(a - b) < 1e-12, (f["cond"], f["nivel"], k, f[k], f0[k])

    out, pvals = [], {}
    for i, f in enumerate(filas):
        clave = _clave(f["deteccion"], f["falsas_alarmas"], f["perdida"], f["nis"])
        c = next(c for c in CAPTURAS if c["clave"] == clave)
        dif = c["det"] - c["azar"]
        ok = np.isfinite(dif)
        n = int(ok.sum())
        p = float("nan")
        if n >= MIN_CORRIDAS and np.any(dif[ok] != 0):
            p = float(stats.wilcoxon(dif[ok], alternative="greater").pvalue)
        fila = {"cond": f["cond"], "mecanismo": f["mecanismo"], "nivel": f["nivel"],
                "repite_B0": _repite_b0(f),
                "perdida": f["perdida"], "deteccion": f["deteccion"], "azar": c["azar_agregado"],
                "falsas_alarmas": f["falsas_alarmas"], "alarma_instantes": f["alarma_instantes"],
                "corridas_prueba": n,
                "dif_mediana": float(np.median(dif[ok])) if n else None,
                "gana_det": float(np.mean(dif[ok] > 0)) if n else None,
                "p": p, "retardo_vaciado": c["retardo_vaciado"],
                "por_corrida": {"det": c["det"].tolist(), "azar": c["azar"].tolist(), "fa": c["fa"].tolist()}}
        out.append(fila)
        if not fila["repite_B0"] and np.isfinite(p):
            pvals[i] = p
    adj = _holm(pvals)
    for i, fila in enumerate(out):
        fila["p_holm"] = adj.get(i)
        fila["en_familia"] = i in adj
    resumen = {"familia": len(adj), "sig_sin_ajuste": int(sum(pvals[i] < 0.05 for i in adj)),
               "sig_holm": int(sum(adj[i] < 0.05 for i in adj)),
               "no_probados": [(f["cond"], f["mecanismo"], f["nivel"]) for i, f in enumerate(out)
                               if not f["repite_B0"] and i not in adj]}
    guardar_json(args.salida / "oe6_niveles.json",
                 {"descripcion": "OE6: deteccion de la alarma por nivel (ver oe6_deteccion_niveles.py)",
                  "alarma_config": R["alarma_config"], "min_corridas": MIN_CORRIDAS,
                  "resumen": resumen, "filas": out})

    print(f"\nFamilia de Holm: {resumen['familia']} pruebas; {resumen['sig_sin_ajuste']} significativas sin ajuste, "
          f"{resumen['sig_holm']} con ajuste. Sin probar: {resumen['no_probados']}")
    def _fmt(x, f):
        return "-" if x is None or not np.isfinite(x) else format(x, f)
    for f in out:
        rv = f["retardo_vaciado"]
        print(f"{f['cond']} {str(f['mecanismo']):15s} {str(f['nivel']):6s} perd {100*f['perdida']:5.1f} "
              f"det {100*f['deteccion']:5.1f} azar {_fmt(100*f['azar'], '5.1f')} fa {_fmt(100*f['falsas_alarmas'], '5.2f')} "
              f"n {f['corridas_prueba']:3d} p {_fmt(f['p'], '.2e')} holm {_fmt(f['p_holm'], '.2e')} "
              f"vac {rv['corridas']:3d} det {_fmt(100*rv['detectadas'] if rv['corridas'] else None, '.0f')} "
              f"ret {rv['retardo_mediano_s']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
