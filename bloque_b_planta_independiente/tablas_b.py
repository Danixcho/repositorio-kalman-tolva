"""
tablas_b.py  -  Tablas, valores y figura del bloque B por condicion (B0 a B5)
=============================================================================
Genera, desde resultados/resultados.json y sin volver a simular:

  resultados/tablas_b_es/*.tex    tablas del informe (espanol)
  resultados/tablas_b_en/*.tex    tablas del articulo (ingles)
  resultados/tablas_b_es/valores_b.tex   cifras citadas en el texto (\\defval)
  resultados/figuras_es/fig_b_reducciones.{pdf,png}   y su version en ingles

Uso:  python3 tablas_b.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import tablas as T  # noqa: E402  (formato comun: num, pct, ic, pval, tabular)
import visualizacion as VZ  # noqa: E402

RAIZ = Path(__file__).parent
RES = RAIZ / "resultados"


def setL(idioma: str):
    T.L = idioma


def tr(es, en):
    return es if T.L == "es" else en


def coma(x: str) -> str:
    return x.replace(".", "{,}") if T.L == "es" else x


def etiqueta(f: dict) -> str:
    m, n = f["mecanismo"], f["nivel"]
    if m == "nominal":
        return tr("Nominal", "Nominal")
    if m == "sigma_v":
        return tr(f"$\\sigma_v = {coma(f'{n:g}')}$\\,m$^3$", f"$\\sigma_v = {n:g}$\\,m$^3$")
    if m == "factor_qe":
        return tr(f"$q_e \\times {coma(f'{n:g}')}$", f"$q_e \\times {n:g}$")
    if m == "rho":
        return tr(f"Coloreado, $\\rho = {coma(f'{n:g}')}$", f"Colored, $\\rho = {n:g}$")
    if m == "factor_descarga":
        return tr(f"Ruido en descarga $\\times {coma(f'{n:g}')}$", f"Noise during dumping $\\times {n:g}$")
    if m == "deriva_total":
        return tr(f"Deriva de {n:g}\\,m$^3$/h", f"Drift {n:g}\\,m$^3$/h")
    if m == "prob_atipico":
        return tr(f"Atípicos, $p = {coma(f'{100*n:g}')}$\\,\\%", f"Outliers, $p = {100*n:g}$\\,\\%")
    if m == "escalon":
        return tr("Caída de 25\\,\\% de la capacidad", "25\\,\\% capacity drop")
    if m == "atoro_s":
        return tr(f"Atoro de {n:g}\\,s", f"Blockage, {n:g}\\,s")
    if m == "razon_area":
        return tr(f"Área boca/fondo $= {coma(f'{n:g}')}$", f"Top/bottom area $= {n:g}$")
    return f"{m} {n}"


def red_ic(c: dict) -> str:
    return f"{T.pct(c['reduccion'])} {T.ic(c['red_ic_inf'], c['red_ic_sup'])}"


# ------------------------------------------------------------------ tablas
def t_tamano(TM: dict) -> str:
    filas = [[str(g["M"]), T.num(100 * g["V"], 1), T.num(100 * g["e"], 1),
              tr("Sí", "Yes") if max(g["V"], g["e"]) <= TM["meta_semiamplitud"] else "No"]
             for g in TM["grilla"]]
    cab = [tr("$M$ & Volumen [p.\\,p.] & Tasa [p.\\,p.] & $\\leq$ meta",
              "$M$ & Volume [pp] & Rate [pp] & $\\leq$ target")]
    return T.tabular("@{}rrrc@{}", cab, filas)


def t_b0(R: dict) -> str:
    E2 = R["E2"]
    filas = []
    for k in ("medicion", "media_movil", "regresion_local", "kalman"):
        rv = E2["V"][k]["rmse"]
        ke = {"medicion": "dif_finitas", "media_movil": None}.get(k, k)
        re_ = T.media_ic(E2["e"][ke]["rmse"]) if ke else "---"
        if k == "kalman":
            cv, ce = "---", "---"
        else:
            cv = red_ic(E2["comparaciones"]["V"][k])
            ce = red_ic(E2["comparaciones"]["e"][ke]) if ke else "---"
        n = T.nombre(k) + (tr("\\textsuperscript{a}", "\\textsuperscript{a}") if k == "medicion" else "")
        re_ = T.sig(E2["e"][ke]["rmse"]["media"], 3) if ke else "---"
        filas.append([n, T.sig(rv["media"], 3), re_, cv, ce])
    cab = [tr("Estimador & \\multicolumn{2}{c}{RMSE} & \\multicolumn{2}{c}{Reducción del filtro [\\%]} \\\\",
              "Estimator & \\multicolumn{2}{c}{RMSE} & \\multicolumn{2}{c}{Filter reduction [\\%]} \\\\"),
           "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}",
           tr(" & $V$ [m$^3$] & $e$ [m$^3$/s] & en $V$ & en $e$",
              " & $V$ [m$^3$] & $e$ [m$^3$/s] & in $V$ & in $e$")]
    return T.tabular("@{}lrrll@{}", cab, filas)


def t_b0_vaciado(R: dict) -> str:
    E2, E2b, E2c = R["E2"], R["E2b"], R["E2c"]
    pv = E2["por_vaciado"]
    filas = [
        [tr("Todas", "All") + f" ({R['M_usado']})", red_ic(E2["V"]["_kf_vs_ref"]), red_ic(E2["e"]["_kf_vs_ref"]),
         T.num(E2["nees_medio"], 2), T.num(E2["nis_medio"], 3)],
        [tr("Sin vaciado", "No emptying") + f" ({pv['sin_vaciado']['n_corridas']})",
         red_ic(pv["sin_vaciado"]["V"]["kf_vs_rl"]), red_ic(pv["sin_vaciado"]["e"]["kf_vs_rl"]),
         T.num(pv["sin_vaciado"]["nees_medio"], 2), T.num(pv["sin_vaciado"]["nis_medio"], 3)],
        [tr("Con vaciado", "With emptying") + f" ({pv['con_vaciado']['n_corridas']})",
         red_ic(pv["con_vaciado"]["V"]["kf_vs_rl"]), red_ic(pv["con_vaciado"]["e"]["kf_vs_rl"]),
         T.num(pv["con_vaciado"]["nees_medio"], 2), T.num(pv["con_vaciado"]["nis_medio"], 3)],
        [tr("Con vaciado, sin saturación (ablación)", "With emptying, no saturation (ablation)"),
         red_ic(E2c["con_vaciado"]["V"]["kf_vs_rl"]), red_ic(E2c["con_vaciado"]["e"]["kf_vs_rl"]),
         T.num(E2c["con_vaciado"]["nees_medio"], 2), T.num(E2c["con_vaciado"]["nis_medio"], 3)],
        [tr(f"Todas, filtro con $q_e \\times {coma(f'{E2b['factor_V']:g}')}$ (calibrado)",
            f"All, filter with $q_e \\times {E2b['factor_V']:g}$ (calibrated)"),
         red_ic(E2b["V"]["todas"]), "---", "---", "---"],
    ]
    cab = [tr("Corridas & Red.\\ en $V$ frente a RL [\\%] & Red.\\ en $e$ frente a RL [\\%] & NEES & NIS",
              "Runs & Red.\\ in $V$ vs.\\ LR [\\%] & Red.\\ in $e$ vs.\\ LR [\\%] & NEES & NIS")]
    return T.tabular("@{}>{\\raggedright\\arraybackslash}p{4.6cm}llrr@{}", cab, filas, reglas=[2])


def _es_nominal_repetida(f: dict) -> bool:
    """B1 con sigma_v = 10 y B2 con q_e x 1 repiten la condicion nominal B0."""
    return (f["cond"] == "B1" and f["nivel"] == 10.0) or (f["cond"] == "B2" and f["nivel"] == 1.0)


def holm(R: dict) -> dict:
    """Ajuste de Holm sobre la familia de pruebas de Wilcoxon de la Tabla de B0 a B5.

    La familia son las condiciones distintas (B0 y los niveles que no repiten B0) por
    dos variables (volumen y tasa). Devuelve {(cond, mecanismo, nivel, var): p_ajustado}
    y el resumen de la familia. Se agrego tras la retroalimentacion de la Sumativa 2.
    """
    pruebas = []
    for f in R["B"]:
        if _es_nominal_repetida(f):
            continue
        for var in ("V", "e"):
            pruebas.append(((f["cond"], f["mecanismo"], f["nivel"], var), f[f"{var}_vs_rl"]["p_wilcoxon"]))
    m = len(pruebas)
    orden = sorted(range(m), key=lambda i: pruebas[i][1])
    ajust, acum = {}, 0.0
    for rango, i in enumerate(orden):
        acum = max(acum, min(1.0, (m - rango) * pruebas[i][1]))
        ajust[pruebas[i][0]] = acum
    crudas = sum(p < 0.05 for _, p in pruebas)
    tras = sum(ajust[k] < 0.05 for k, _ in pruebas)
    pierden = [k for k, p in pruebas if p < 0.05 <= ajust[k]]
    return {"ajust": ajust, "m": m, "crudas": crudas, "holm": tras, "pierden": pierden}


def t_resumen(R: dict) -> str:
    """Indicador de OE5 (longtable, informe). Marca con daga los p que no resisten Holm."""
    H = holm(R)["ajust"]
    out = []
    prev = None
    for f in R["B"]:
        if prev is not None and f["cond"] != prev:
            out.append("\\midrule")
        prev = f["cond"]

        def pv(var):
            p = f[f"{var}_vs_rl"]["p_wilcoxon"]
            k = (f["cond"], f["mecanismo"], f["nivel"], var)
            if _es_nominal_repetida(f):
                k = ("B0", "nominal", "---", var)
            marca = "\\textsuperscript{\\dag}" if (p < 0.05 <= H[k]) else ""
            return T.pval(p) + marca

        out.append(" & ".join([
            f["cond"], etiqueta(f), T.pct(f["V_vs_cruda"]["reduccion"]),
            red_ic(f["V_vs_rl"]), pv("V"),
            red_ic(f["e_vs_rl"]), pv("e"),
            T.num(f["nis"], 2)]) + " \\\\")
    return "\n".join(out) + "\n"


SEL_PAPER = [("B0", "nominal", "---"), ("B1", "sigma_v", 2.0), ("B1", "sigma_v", 40.0),
             ("B2", "factor_qe", 0.1), ("B2", "factor_qe", 3.0), ("B3", "rho", 0.8),
             ("B3", "factor_descarga", 3.0), ("B3", "deriva_total", 20.0),
             ("B3", "prob_atipico", 0.02), ("B4", "escalon", 0.75), ("B4", "atoro_s", 300.0),
             ("B5", "razon_area", 2.0)]


def t_resumen_paper(R: dict) -> str:
    filas, reglas, prev = [], [], None
    idx = {(f["cond"], f["mecanismo"], f["nivel"]): f for f in R["B"]}
    for i, k in enumerate(SEL_PAPER):
        f = idx[k]
        if prev is not None and f["cond"] != prev:
            reglas.append(i - 1)
        prev = f["cond"]
        filas.append([f["cond"], etiqueta(f), T.pct(f["V_vs_cruda"]["reduccion"]),
                      red_ic(f["V_vs_rl"]), red_ic(f["e_vs_rl"]), T.num(f["nis"], 2)])
    cab = ["Cond. & Mechanism & $V$ vs.\\ raw & $V$ vs.\\ LR & $e$ vs.\\ LR & NIS"]
    return T.tabular("@{}llrllr@{}", cab, filas, reglas=reglas)


def _alarma_mecanismos(R: dict) -> list:
    """Filas de deteccion por mecanismo: (clave, fila de R['B'], retardo o None)."""
    idx = {(f["cond"], f["mecanismo"], f["nivel"]): f for f in R["B"]}
    B4 = R["B4_atoros"]
    ia = B4["duraciones_s"].index(300.0)
    return [
        ("vac", idx[("B0", "nominal", "---")], R["E2"]["retardo_vaciado"]),
        ("esc", idx[("B4", "escalon", 0.75)], R["E4"]["retardo_alarma"]),
        ("ato", idx[("B4", "atoro_s", 300.0)], B4["retardo_alarma"][ia]),
        ("der", idx[("B3", "deriva_total", 20.0)], None),
    ]


def t_alarma(R: dict) -> str:
    """Avance de OE6. La deteccion por instante es la medida fijada en la Seccion de
    criterios; la fraccion de corridas detectadas y el retardo son complementarios."""
    al = R["E2"]["alarma"]
    fa = al["falsas_alarmas_ic"]

    def ret(r):
        if r is None or r["retardo_mediano_s"] is None:
            return "---"
        return f"{T.num(r['retardo_mediano_s'], 0)} ({T.num(r['retardo_p90_s'], 0)})"

    def det(r):
        if r is None:
            return "---"
        return T.pct(r["detectadas"], 0, False) + f" ({r['corridas']})"

    nombres = {
        "vac": tr("Vaciado de la tolva (B0)", "Hopper emptying (B0)"),
        "esc": tr("Caída de 25\\,\\% de la capacidad (B4)", "25\\,\\% capacity drop (B4)"),
        "ato": tr("Atoro de 300\\,s (B4)", "300\\,s blockage (B4)"),
        "der": tr("Deriva de 20\\,m$^3$/h (B3)", "Drift 20\\,m$^3$/h (B3)"),
    }
    ep = al["episodios_falsos_por_hora"]
    L = []
    ancho = tr("5.4cm", "2.3cm")  # el artículo va a una columna IEEE, sin reescalar
    L.append("\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{" + ancho + "}rrrr@{}}")
    L.append("\\toprule")
    L.append(tr("\\multicolumn{5}{@{}l}{\\textit{(a) Falsas alarmas en B0}} \\\\",
                "\\multicolumn{5}{@{}l}{\\textit{(a) False alarms in B0}} \\\\"))
    L.append(tr("Tasa por instante (meta $\\leq 1$\\,\\%)", "Per-instant rate (target $\\leq 1$\\,\\%)")
             + f" & \\multicolumn{{4}}{{l}}{{{T.pct(fa['media'], 2, False)}\\,\\% "
             + f"{T.ic(fa['ic_inf'], fa['ic_sup'], lambda x: T.pct(x, 2, False))}}} \\\\")
    L.append(tr("Episodios falsos por hora", "False episodes per hour")
             + f" & \\multicolumn{{4}}{{l}}{{{T.num(ep, 1)} "
             + tr(f"(uno cada {T.num(60 / ep, 0)} min)", f"(one every {T.num(60 / ep, 0)} min)") + "} \\\\")
    L.append(tr("Corridas con al menos una falsa alarma", "Runs with at least one false alarm")
             + f" & \\multicolumn{{4}}{{l}}{{{T.pct(al['corridas_con_falsa_alarma'], 0, False)}\\,\\%}} \\\\")
    L.append("\\midrule")
    L.append(tr("\\multicolumn{5}{@{}l}{\\textit{(b) Detección por mecanismo}} \\\\",
                "\\multicolumn{5}{@{}l}{\\textit{(b) Detection by mechanism}} \\\\"))
    L.append(tr("Mecanismo & \\makecell[r]{Instantes\\\\con pérdida [\\%]} & \\makecell[r]{Detección por\\\\instante [\\%]} & "
                "\\makecell[r]{Corridas\\\\detectadas [\\%]} & \\makecell[r]{Retardo\\\\{[s]}} \\\\",
                "Mechanism & \\makecell[r]{Instants\\\\with loss [\\%]} & \\makecell[r]{Per-instant\\\\detection [\\%]} & "
                "\\makecell[r]{Runs\\\\detected [\\%]} & \\makecell[r]{Delay\\\\{[s]}} \\\\"))
    L.append("\\midrule")
    for clave, f, r in _alarma_mecanismos(R):
        L.append(" & ".join([nombres[clave], T.pct(f["perdida"], 1, False), T.pct(f["deteccion"], 1, False),
                             det(r), ret(r)]) + " \\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ valores
def valores(R: dict) -> str:
    setL("es")
    v = {}
    E2 = R["E2"]
    pv = E2["por_vaciado"]

    def put(k, x):
        v[k] = x

    put("M", str(R["M_usado"]))
    TM = R["tamano_muestral"]
    put("tm.meta", T.num(100 * TM["meta_semiamplitud"], 1))
    put("tm.dif", T.num(100 * TM["diferencia_minima"], 0))
    put("tm.pilV", T.pct(TM["piloto_reduccion_V"]))
    put("tm.pile", T.pct(TM["piloto_reduccion_e"]))
    g = {x["M"]: x for x in TM["grilla"]}
    put("tm.hw50V", T.num(100 * g[50]["V"], 1))
    put("tm.hwMV", T.num(100 * g[R["M_usado"]]["V"], 1))
    put("tm.hwMe", T.num(100 * g[R["M_usado"]]["e"], 1))
    put("vac.n", str(R["proceso"]["corridas_con_vaciado"]))
    put("vac.pct", T.pct(R["proceso"]["corridas_con_vaciado"] / R["M_usado"], 0, False))
    put("vac.tiempo", T.pct(R["proceso"]["fraccion_tiempo_vacia"]["media"], 1, False))
    for var in ("V", "e"):
        c = E2["V" if var == "V" else "e"]["_kf_vs_ref"]
        put(f"b0.{var}", T.pct(c["reduccion"])); put(f"b0.{var}.ic", T.ic(c["red_ic_inf"], c["red_ic_sup"]))
        put(f"b0.{var}.p", T.pval(c["p_wilcoxon"])); put(f"b0.{var}.gana", T.pct(c["gana_filtro"], 0, False))
        put(f"b0.{var}.med", T.pct(c["red_mediana"]))
        for gname in ("sin_vaciado", "con_vaciado"):
            cc = pv[gname][var]["kf_vs_rl"]
            put(f"b0.{gname}.{var}", T.pct(cc["reduccion"]))
            put(f"b0.{gname}.{var}.ic", T.ic(cc["red_ic_inf"], cc["red_ic_sup"]))
            put(f"b0.{gname}.{var}.p", T.pval(cc["p_wilcoxon"]))
            put(f"b0.{gname}.{var}.gana", T.pct(cc["gana_filtro"], 0, False))
            cc = R["E2c"][gname][var]["kf_vs_rl"]
            put(f"abl.{gname}.{var}", T.pct(cc["reduccion"]))
    put("b0.cruda.V", T.pct(E2["comparaciones"]["V"]["medicion"]["reduccion"]))
    put("b0.cruda.e", T.pct(E2["comparaciones"]["e"]["dif_finitas"]["reduccion"]))
    put("b0.mm.V", T.pct(E2["comparaciones"]["V"]["media_movil"]["reduccion"]))
    put("b0.nees", T.num(E2["nees_medio"], 1)); put("b0.nis", T.num(E2["nis_medio"], 2))
    for gname in ("sin_vaciado", "con_vaciado"):
        put(f"b0.{gname}.n", str(pv[gname]["n_corridas"]))
        put(f"b0.{gname}.nees", T.num(pv[gname]["nees_medio"], 2))
        put(f"b0.{gname}.nis", T.num(pv[gname]["nis_medio"], 2))
        put(f"abl.{gname}.nees", T.num(R["E2c"][gname]["nees_medio"], 2))
    put("b0.W", str(E2["ventanas"]["rl_V"]))
    put("b2b.f", T.num(R["E2b"]["factor_V"], 0))
    put("b2b.V", T.pct(R["E2b"]["V"]["todas"]["reduccion"]))
    put("b2b.V.con", T.pct(R["E2b"]["V"]["con_vaciado"]["reduccion"]))
    put("vest.min", T.num(E2["V_estimado_min"], 1))
    put("vest.neg", T.pct(E2["fraccion_V_estimado_negativo"], 1, False))
    put("p21", T.num(-E2["P21_sobre_P11"], 4))
    put("p21.ej", T.num(-E2["P21_sobre_P11"] * abs(E2["V_estimado_min"]), 2))
    # alarma
    al = E2["alarma"]; fa = al["falsas_alarmas_ic"]
    put("al.umbral", T.num(R["alarma_config"]["umbral"], 3))
    put("al.umbralteo", T.num(R["alarma_config"]["umbral_teorico"], 3))
    put("al.calfa", T.pct(R["alarma_config"]["calibracion_teorico"]["falsas_alarmas_instantes"], 2, False))
    put("al.fa", T.pct(fa["media"], 2, False))
    put("al.fa.ic", T.ic(fa["ic_inf"], fa["ic_sup"], lambda x: T.pct(x, 2, False)))
    put("al.ep", T.num(al["episodios_falsos_por_hora"], 1))
    put("al.corr", T.pct(al["corridas_con_falsa_alarma"], 0, False))
    rv = E2["retardo_vaciado"]
    put("al.vac.det", T.pct(rv["detectadas"], 0, False)); put("al.vac.ret", T.num(rv["retardo_mediano_s"], 0))
    put("al.vac.p90", T.num(rv["retardo_p90_s"], 0))
    r4 = R["E4"]["retardo_alarma"]
    put("al.esc.det", T.pct(r4["detectadas"], 0, False)); put("al.esc.ret", T.num(r4["retardo_mediano_s"], 0))
    ia = R["B4_atoros"]["duraciones_s"].index(300.0)
    ra = R["B4_atoros"]["retardo_alarma"][ia]
    put("al.ato.det", T.pct(ra["detectadas"], 0, False)); put("al.ato.ret", T.num(ra["retardo_mediano_s"], 0))
    # deteccion por instante (medida fijada en la Seccion de criterios) y su contexto
    for clave, f, _r in _alarma_mecanismos(R):
        put(f"al.{clave}.inst", T.pct(f["deteccion"], 1, False))
        put(f"al.{clave}.perd", T.pct(f["perdida"], 1, False))
        put(f"al.{clave}.activa", T.pct(f["alarma_instantes"], 1, False))
    put("al.ep.min", T.num(60 / al["episodios_falsos_por_hora"], 0))
    put("al.ep.turno", T.num(12 * al["episodios_falsos_por_hora"], 0))
    # comparaciones multiples (Holm), agregado tras la retroalimentacion de la Sumativa 2
    H = holm(R)
    put("holm.m", str(H["m"])); put("holm.cond", str(H["m"] // 2))
    put("holm.crudas", str(H["crudas"])); put("holm.ajust", str(H["holm"]))
    put("holm.pierden", str(len(H["pierden"])))
    # desglose exploratorio de la deteccion por instante en B0 (desglose_alarma.py)
    fd = RES / "desglose_alarma_b0.json"
    if fd.exists():
        D = json.loads(fd.read_text(encoding="utf-8"))
        for clave, blq in (("sinvac", D["por_corrida"]["sin_vaciado"]),
                           ("convac", D["por_corrida"]["con_vaciado"]),
                           ("sat", D["por_momento"]["durante_saturacion"]),
                           ("post", D["por_momento"]["30_min_despues_de_saturar"]),
                           ("leve", D["por_severidad_nees60"]["2.65-5"]),
                           ("grave", D["por_severidad_nees60"]["100-inf"])):
            put(f"ds.{clave}.frac", T.pct(blq["fraccion_de_la_perdida"], 0, False))
            put(f"ds.{clave}.det", T.pct(blq["deteccion_por_instante"], 0, False))
        put("ds.sinvac.activa", T.pct(D["alarma_activa"]["sin_vaciado"], 1, False))
    # condiciones seleccionadas
    idx = {(f["cond"], f["mecanismo"], f["nivel"]): f for f in R["B"]}

    def cond(clave, f):
        put(f"{clave}.V", T.pct(f["V_vs_rl"]["reduccion"])); put(f"{clave}.e", T.pct(f["e_vs_rl"]["reduccion"]))
        put(f"{clave}.V.ic", T.ic(f["V_vs_rl"]["red_ic_inf"], f["V_vs_rl"]["red_ic_sup"]))
        put(f"{clave}.e.ic", T.ic(f["e_vs_rl"]["red_ic_inf"], f["e_vs_rl"]["red_ic_sup"]))
        put(f"{clave}.Vc", T.pct(f["V_vs_cruda"]["reduccion"]))
        put(f"{clave}.nis", T.num(f["nis"], 2)); put(f"{clave}.nees", T.num(f["nees"], 1))

    for s_ in (2.0, 5.0, 20.0, 40.0):
        cond(f"b1.{int(s_)}", idx[("B1", "sigma_v", s_)])
    for f_ in (0.01, 0.1, 0.3, 3.0, 10.0, 100.0):
        cond("b2." + f"{f_:g}".replace(".", "p"), idx[("B2", "factor_qe", f_)])
    for r_ in (0.5, 0.8, 0.95):
        cond("b3.rho" + f"{r_:g}".replace(".", "p"), idx[("B3", "rho", r_)])
    for f_ in (2.0, 3.0, 5.0):
        cond(f"b3.fd{int(f_)}", idx[("B3", "factor_descarga", f_)])
    for b_ in (10.0, 20.0, 40.0):
        cond(f"b3.der{int(b_)}", idx[("B3", "deriva_total", b_)])
    for p_ in (0.01, 0.02, 0.05):
        cond(f"b3.at{int(round(100 * p_))}", idx[("B3", "prob_atipico", p_)])
    cond("b4.esc", idx[("B4", "escalon", 0.75)])
    for d_ in (120.0, 300.0, 600.0):
        cond(f"b4.ato{int(d_)}", idx[("B4", "atoro_s", d_)])
        tr_ = R["B4_atoros"]["tramo"][R["B4_atoros"]["duraciones_s"].index(d_)]["kf_vs_rl"]
        put(f"b4.ato{int(d_)}.tramo", T.pct(tr_["reduccion"]))
    for r_ in (1.5, 2.0, 3.0):
        cond("b5.r" + f"{r_:g}".replace(".", "p"), idx[("B5", "razon_area", r_)])
    lineas = ["% Generado por tablas_b.py desde resultados.json. No editar."]
    lineas += [f"\\defval{{b.{k}}}{{{x}}}" for k, x in sorted(v.items())]
    return "\n".join(lineas) + "\n"


# ------------------------------------------------------------------ figura
FIG_SEL = [("B0", "nominal", "---"), ("B1", "sigma_v", 2.0), ("B1", "sigma_v", 40.0),
           ("B2", "factor_qe", 0.1), ("B2", "factor_qe", 3.0), ("B2", "factor_qe", 100.0),
           ("B3", "rho", 0.8), ("B3", "factor_descarga", 3.0), ("B3", "deriva_total", 20.0),
           ("B3", "prob_atipico", 0.02), ("B4", "escalon", 0.75), ("B4", "atoro_s", 300.0),
           ("B5", "razon_area", 2.0)]


def _etq_plana(f: dict, idioma: str) -> str:
    T.L = idioma
    s = etiqueta(f)
    for a, b in (("$\\sigma_v = ", "σv = "), ("$q_e \\times ", "qe × "), ("$\\rho = ", "ρ = "),
                 ("$\\times ", "× "), ("$p = ", "p = "), ("$= ", "= "), ("\\,m$^3$/h", " m³/h"),
                 ("\\,m$^3$", " m³"), ("\\,\\%", " %"), ("\\,s", " s"), ("{,}", ","), ("$", "")):
        s = s.replace(a, b)
    return f"{f['cond']}  {s}"


def figura(R: dict, idioma: str, salida: Path):
    VZ._estilo(idioma)
    idx = {(f["cond"], f["mecanismo"], f["nivel"]): f for f in R["B"]}
    filas = [idx[k] for k in FIG_SEL]
    n = len(filas)
    ancho = VZ.ANCHO[idioma]
    fig, axs = plt.subplots(1, 2, figsize=(ancho, 0.24 * n + 0.9), sharey=True)
    y = np.arange(n)[::-1]
    for ax, var, tit in ((axs[0], "V_vs_rl", tr_fig(idioma, "Volumen", "Volume")),
                         (axs[1], "e_vs_rl", tr_fig(idioma, "Tasa de extracción", "Extraction rate"))):
        r = np.array([100 * f[var]["reduccion"] for f in filas])
        lo = np.array([100 * f[var]["red_ic_inf"] for f in filas])
        hi = np.array([100 * f[var]["red_ic_sup"] for f in filas])
        col = np.where(lo > 0, VZ.C_KF, np.where(hi < 0, VZ.C_RL, VZ.C_GRIS))
        ax.axvline(0, color=VZ.C_GRIS, lw=0.8)
        for yi, ri, l, h, c in zip(y, r, lo, hi, col):
            ax.plot([l, h], [yi, yi], color=c, lw=1.4, solid_capstyle="butt")
            ax.plot(ri, yi, "o", color=c, ms=3.8)
        ax.set_title(tit)
        ax.grid(axis="y", visible=False)
        VZ._coma(ax, idioma, "x")
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([_etq_plana(f, idioma) for f in filas])
    axs[0].set_xlim(-60, 25)
    axs[1].set_xlim(-60, 25)
    fig.supxlabel(tr_fig(idioma, "Reducción del RMSE del filtro frente a la regresión local [%] (IC 95 %)",
                         "Filter RMSE reduction vs. local regression [%] (95 % CI)"),
                  fontsize=plt.rcParams["axes.labelsize"])
    VZ._guardar(fig, salida, "fig_b_reducciones")


def tr_fig(idioma, es, en):
    return es if idioma == "es" else en


def main():
    R = json.loads((RES / "resultados.json").read_text(encoding="utf-8"))["resultados"]
    for idioma in ("es", "en"):
        setL(idioma)
        d = RES / f"tablas_b_{idioma}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "tab_b_tamano.tex").write_text(t_tamano(R["tamano_muestral"]), encoding="utf-8")
        (d / "tab_b0.tex").write_text(t_b0(R), encoding="utf-8")
        (d / "tab_b0_vaciado.tex").write_text(t_b0_vaciado(R), encoding="utf-8")
        (d / "tab_b_resumen_filas.tex").write_text(t_resumen(R), encoding="utf-8")
        (d / "tab_b_alarma.tex").write_text(t_alarma(R), encoding="utf-8")
        if idioma == "en":
            (d / "tab_b_resumen_paper.tex").write_text(t_resumen_paper(R), encoding="utf-8")
        figura(R, idioma, RES / f"figuras_{idioma}")
    (RES / "tablas_b_es" / "valores_b.tex").write_text(valores(R), encoding="utf-8")
    print("Tablas, valores y figura del bloque B generados.")


if __name__ == "__main__":
    main()
