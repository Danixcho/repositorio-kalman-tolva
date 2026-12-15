"""
tablas_oe.py  -  Tablas y valores LaTeX de OE6 y OE7 (Sumativa 3)
=================================================================
Lee resultados/oe6_niveles.json y resultados/oe7_restricciones.json y escribe,
en tablas_b_es/ y tablas_b_en/ (o en --salida/tablas_b_es, --salida/tablas_b_en):

  tab_oe6_niveles.tex   deteccion de la alarma en B0 y en los 34 niveles de B1 a B5
  tab_oe7.tex           filtro con restricciones en las corridas de B0 con vaciado
  valores_oe.tex        cifras citadas en el texto (\\defval{clave}{valor})

Solo da formato: no recalcula nada, salvo las comparaciones de la Tabla de OE7,
que se rehacen con evaluador.comparar a partir de los RMSE por corrida guardados.

Uso:  python3 tablas_oe.py [--resultados DIR] [--salida DIR]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import tablas as T
import tablas_b as TB
from evaluador import comparar

RAIZ = Path(__file__).parent


def _nada(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _pct(x, nd=1):
    return "---" if _nada(x) else T.pct(x, nd, signo=False)


def _p(p):
    return "---" if _nada(p) else T.pval(p)


def _f(x, nd=2):
    return "---" if _nada(x) else T.num(x, nd)


def t_oe6(O: dict) -> str:
    filas, reglas, prev = [], [], None
    for i, f in enumerate(O["filas"]):
        if prev is not None and f["cond"] != prev:
            reglas.append(i - 1)
        prev = f["cond"]
        rv = f["retardo_vaciado"]
        vac = "---" if not rv["corridas"] else f"{T.num(100 * rv['detectadas'], 0)} ({rv['corridas']})"
        ret = "---" if rv.get("retardo_mediano_s") is None else T.num(rv["retardo_mediano_s"], 0)
        ph = "= B0" if f["repite_B0"] else _p(f["p_holm"])
        if not f["repite_B0"] and f["p_holm"] is not None and f["p_holm"] >= 0.05:
            ph += "\\textsuperscript{\\dag}"
        filas.append([f["cond"], TB.etiqueta(f), _pct(f["perdida"]), _pct(f["deteccion"]), _pct(f["azar"]),
                      _pct(f["falsas_alarmas"], 2), vac, ret, ph])
    cab = [TB.tr("Cond. & Nivel & \\makecell[r]{Pérdida\\\\{[\\%]}} & \\makecell[r]{Detección\\\\{[\\%]}} & "
                 "\\makecell[r]{Azar\\\\{[\\%]}} & \\makecell[r]{Falsas\\\\alarmas [\\%]} & "
                 "\\makecell[r]{Vaciados\\\\detectados [\\%]} & \\makecell[r]{Retardo\\\\{[s]}} & "
                 "\\makecell[r]{$p$\\\\(Holm)}",
                 "Cond. & Level & \\makecell[r]{Loss\\\\{[\\%]}} & \\makecell[r]{Detection\\\\{[\\%]}} & "
                 "\\makecell[r]{Chance\\\\{[\\%]}} & \\makecell[r]{False\\\\alarms [\\%]} & "
                 "\\makecell[r]{Emptyings\\\\detected [\\%]} & \\makecell[r]{Delay\\\\{[s]}} & "
                 "\\makecell[r]{$p$\\\\(Holm)}")]
    return T.tabular("@{}llrrrrrrr@{}", cab, filas, reglas=reglas)


def _red(c: dict) -> str:
    return f"{T.pct(c['reduccion'])} {T.ic(c['red_ic_inf'], c['red_ic_sup'])}"


def _F(d: dict) -> str:
    return f"{T.num(d['F'], 2)} {T.ic(d['F_ic_inf'], d['F_ic_sup'], f=lambda x: T.num(x, 2))}"


def t_oe7(O: dict) -> str:
    pc = O["por_corrida"]
    con = np.array(pc["con_vaciado"], dtype=bool)
    rl = {v: np.array(pc["rl"][v]) for v in ("V", "e")}
    kf = {v: np.array(pc["kalman"][v]) for v in ("V", "e")}
    rlc = O["rl_con_restricciones"]
    filas = []
    k0 = {v: comparar(kf[v][con], rl[v][con]) for v in ("V", "e")}
    filas.append([TB.tr("Filtro sin restricciones", "Unconstrained filter"),
                  _red(k0["V"]), T.num(0.0, 2), _red(k0["e"]), T.num(0.0, 2),
                  _red(rlc["filtro_sin_restricciones_vs_rlc_con_vaciado"]["V"]),
                  _red(rlc["filtro_sin_restricciones_vs_rlc_con_vaciado"]["e"])])
    filas.append([TB.tr("Ablación\\textsuperscript{a}", "Ablation\\textsuperscript{a}"),
                  T.pct(O["r_abl"]["V"]), T.num(1.0, 2), T.pct(O["r_abl"]["e"]), T.num(1.0, 2), "---", "---"])
    nombres = {"proy_V": TB.tr("Proyección, $V$", "Projection, $V$"),
               "proy_Ve": TB.tr("Proyección, $V$, $e$ (principal)", "Projection, $V$, $e$ (primary)"),
               "proy_Ve_realim": TB.tr("\\makecell[l]{Proyección, $V$, $e$,\\\\realimentada}", "Projection, $V$, $e$, fed back")}
    for n in ("proy_V", "proy_Ve", "proy_Ve_realim"):
        d = O["variantes"][n]
        filas.append([nombres[n], _red(d["V"]["vs_rl"]["con_vaciado"]), _F(d["V"]),
                      _red(d["e"]["vs_rl"]["con_vaciado"]), _F(d["e"]),
                      _red(rlc[f"{n}_vs_rlc_con_vaciado"]["V"]), _red(rlc[f"{n}_vs_rlc_con_vaciado"]["e"])])
    cab = ["& \\multicolumn{4}{c}{" + TB.tr("Frente a la regresión local (RL)", "Against the local regression (LR)")
           + "} & \\multicolumn{2}{c}{" + TB.tr("Frente a la RL restringida", "Against the constrained LR") + "} \\\\",
           "\\cmidrule(lr){2-5}\\cmidrule(l){6-7}",
           TB.tr("Estimador & $V$ [\\%] & $F_V$ & $e$ [\\%] & $F_e$ & $V$ [\\%] & $e$ [\\%]",
                 "Estimator & $V$ [\\%] & $F_V$ & $e$ [\\%] & $F_e$ & $V$ [\\%] & $e$ [\\%]")]
    return T.tabular("@{}lllllll@{}", cab, filas, reglas=[1])


def valores(O6: dict, O7: dict) -> str:
    """Cifras del texto, en el idioma vigente (T.L)."""
    v = {}
    P = O7["variantes"]["proy_Ve"]
    R = O7["variantes"]["proy_Ve_realim"]
    Vv = O7["variantes"]["proy_V"]
    rlc = O7["rl_con_restricciones"]
    s = lambda x, nd=1: T.pct(x, nd, signo=False)          # noqa: E731
    v["oe7.r0V"] = T.pct(O7["r0"]["V"]); v["oe7.r0e"] = T.pct(O7["r0"]["e"])
    v["oe7.rablV"] = T.pct(O7["r_abl"]["V"]); v["oe7.rable"] = T.pct(O7["r_abl"]["e"])
    for var in ("V", "e"):
        c = P[var]["vs_rl"]["con_vaciado"]
        v[f"oe7.rc{var}"] = s(c["reduccion"]); v[f"oe7.rc{var}.lo"] = s(c["red_ic_inf"])
        v[f"oe7.rc{var}.hi"] = s(c["red_ic_sup"]); v[f"oe7.gana{var}"] = T.num(100 * c["gana_filtro"], 0)
        v[f"oe7.F{var}"] = T.num(P[var]["F"], 2)
        v[f"oe7.F{var}.lo"] = T.num(P[var]["F_ic_inf"], 2); v[f"oe7.F{var}.hi"] = T.num(P[var]["F_ic_sup"], 2)
        v[f"oe7.todas{var}"] = s(P[var]["vs_rl"]["todas"]["reduccion"])
        v[f"oe7.sin{var}"] = s(P[var]["vs_rl"]["sin_vaciado"]["reduccion"])
        v[f"oe7.vsKF{var}"] = s(P[var]["vs_filtro_sin_restricciones_con_vaciado"]["reduccion"])
        v[f"oe7.real.F{var}"] = T.num(R[var]["F"], 2)
        v[f"oe7.Vsolo.F{var}"] = T.num(Vv[var]["F"], 2)
        m = rlc["rl_vs_rl_sin_restricciones_con_vaciado"][var]
        v[f"oe7.rlcmejora{var}"] = s(m["reduccion"])
        c2 = rlc[f"proy_Ve_vs_rlc_con_vaciado"][var]
        v[f"oe7.rlc{var}"] = T.pct(c2["reduccion"]); v[f"oe7.rlc{var}.lo"] = T.pct(c2["red_ic_inf"])
        v[f"oe7.rlc{var}.hi"] = T.pct(c2["red_ic_sup"]); v[f"oe7.rlcgana{var}"] = T.num(100 * c2["gana_filtro"], 0)
        c3 = rlc[f"proy_Ve_realim_vs_rlc_con_vaciado"][var]
        v[f"oe7.real.rlc{var}"] = T.pct(c3["reduccion"])
        c0 = rlc["filtro_sin_restricciones_vs_rlc_con_vaciado"][var]
        v[f"oe7.kf.rlc{var}"] = T.pct(c0["reduccion"])
    v["oe7.proy"] = s(P["fraccion_pasos_proyectados"]["con_vaciado"])
    v["oe7.nees"] = T.num(P["nees_medio_con_vaciado"], 1)
    v["oe7.real.nees"] = T.num(R["nees_medio_con_vaciado"], 1)
    v["oe7.nees0"] = T.num(O7["filtro_sin_restricciones"]["nees_medio_con_vaciado"], 1)
    v["oe7.det0"] = s(O7["filtro_sin_restricciones"]["alarma"]["deteccion_instantes_con_perdida"])
    v["oe7.act0"] = s(O7["filtro_sin_restricciones"]["alarma"]["fraccion_instantes_con_alarma"])
    v["oe7.real.det"] = s(R["alarma"]["deteccion_instantes_con_perdida"])
    v["oe7.real.act"] = s(R["alarma"]["fraccion_instantes_con_alarma"])
    v["oe7.real.fa"] = s(R["alarma"]["falsas_alarmas_instantes"], 2)
    r6 = O6["resumen"]
    v["oe6.fam"] = str(r6["familia"]); v["oe6.sig0"] = str(r6["sig_sin_ajuste"]); v["oe6.sig"] = str(r6["sig_holm"])
    return "\n".join(f"\\defval{{{k}}}{{{x}}}" for k, x in sorted(v.items())) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Tablas de OE6 y OE7")
    ap.add_argument("--resultados", type=Path, default=RAIZ / "resultados")
    ap.add_argument("--salida", type=Path, default=None)
    a = ap.parse_args(argv)
    O6 = json.loads((a.resultados / "oe6_niveles.json").read_text(encoding="utf-8"))
    O7 = json.loads((a.resultados / "oe7_restricciones.json").read_text(encoding="utf-8"))
    base = a.salida or a.resultados
    for idioma in ("es", "en"):
        TB.setL(idioma)
        d = base / f"tablas_b_{idioma}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "tab_oe6_niveles.tex").write_text(t_oe6(O6), encoding="utf-8")
        (d / "tab_oe7.tex").write_text(t_oe7(O7), encoding="utf-8")
        (d / "valores_oe.tex").write_text(valores(O6, O7), encoding="utf-8")
    print(f"Tablas de OE6 y OE7 escritas en {base}/tablas_b_es y {base}/tablas_b_en")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
