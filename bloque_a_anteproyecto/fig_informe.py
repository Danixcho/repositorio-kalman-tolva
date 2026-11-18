"""Figura de la re-ejecucion con limites fisicos (informe en espanol y paper en ingles).

Uso: python fig_informe.py <directorio_salida> <es|en>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from modelo_tolva import ParametrosTolva
from reejecucion_limites import generar, filtrar

TINTA = "#0b0b0b"
TINTA2 = "#52514e"
REJILLA = "#e1e0d9"
EJE = "#c3c2b7"
AZUL = "#2a78d6"
NARANJA = "#eb6834"
GRIS = "#898781"
VACIO = "#f3d9cf"

T = {
    "es": dict(a="(a) Reducción del MSE del volumen por corrida",
               b="(b) Corrida {i}: la tolva se vacía y el filtro lineal estima volumen negativo",
               sin="Modelo sin límites (anteproyecto)", con_ok="Con límites, sin vaciado",
               con_v="Con límites, con vaciado", corr="Corrida (ordenada por reducción con límites)",
               red="Reducción del MSE [%]", vac="Extracción saturada (tolva vacía)",
               scada="Lectura SCADA", real="Volumen real", kf="Filtro de Kalman",
               t="Tiempo [s]", v="Volumen [m³]"),
    "en": dict(a="(a) Volume MSE reduction per run",
               b="(b) Run {i}: the hopper empties and the linear filter estimates negative volume",
               sin="Model without limits (block A)", con_ok="With limits, no emptying",
               con_v="With limits, emptying", corr="Run (sorted by reduction with limits)",
               red="MSE reduction [%]", vac="Saturated extraction (empty hopper)",
               scada="SCADA reading", real="True volume", kf="Kalman filter",
               t="Time [s]", v="Volume [m³]"),
}


def main(out: Path, lang: str):
    L = T[lang]
    plt.rcParams.update({
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "legend.fontsize": 7, "axes.edgecolor": EJE, "axes.labelcolor": TINTA2,
        "axes.linewidth": 0.8, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": REJILLA, "grid.linewidth": 0.6, "axes.facecolor": "white",
        "xtick.color": TINTA2, "ytick.color": TINTA2,
    })
    par = ParametrosTolva()
    d = json.load(open(Path(__file__).parent / "resultados" / "reejecucion_limites.json"))
    sinl = d["anteproyecto_sin_limites_por_corrida"]
    conl = d["corregido_con_limites_por_corrida"]
    red_s = np.array([100 * (1 - x["mse_kf"] / x["mse_scada"]) for x in sinl])
    red_c = np.array([100 * (1 - x["mse_kf"] / x["mse_scada"]) for x in conl])
    vac = np.array([x["hubo_vacio"] for x in conl])
    orden = np.argsort(red_c)[::-1]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.16, 5.4), gridspec_kw={"height_ratios": [1, 1.05]})
    x = np.arange(1, len(orden) + 1)
    ax1.axhline(0, color=TINTA2, lw=0.8)
    ax1.scatter(x, red_s[orden], s=14, color=GRIS, marker="_", lw=1.4, label=L["sin"], zorder=3)
    ok = ~vac[orden]
    ax1.scatter(x[ok], red_c[orden][ok], s=16, color=AZUL, label=L["con_ok"], zorder=4)
    ax1.scatter(x[~ok], red_c[orden][~ok], s=16, color=NARANJA, label=L["con_v"], zorder=4)
    ax1.set_xlim(0, len(x) + 1)
    ax1.set_ylabel(L["red"])
    ax1.set_xlabel(L["corr"])
    ax1.set_title(L["a"], loc="left", color=TINTA2)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)

    # corrida con vaciado y peor desempeno relativo (la misma de la presentacion)
    idx = [i for i, xx in enumerate(conl) if xx["hubo_vacio"]]
    i_sel = max(idx, key=lambda i: conl[i]["mse_kf"] / conl[i]["mse_scada"])
    h = np.random.SeedSequence(par.semilla).spawn(par.M)[i_sel]
    V, tasa, u, y, vacio, lleno = generar(par, np.random.default_rng(h), True)
    xe, nis = filtrar(par, y, u)
    t = np.arange(par.N)
    ax2.fill_between(t, -30, 200, where=vacio, color=VACIO, step="mid", lw=0, label=L["vac"])
    ax2.plot(t, y, color=NARANJA, lw=0.5, alpha=0.55, label=L["scada"])
    ax2.plot(t, V, color=TINTA, lw=1.4, ls="--", label=L["real"])
    ax2.plot(t, xe[:, 0], color=AZUL, lw=1.2, label=L["kf"])
    ax2.axhline(0, color=TINTA2, lw=0.6)
    ax2.set_ylim(-25, max(V.max(), y.max()) + 10)
    ax2.set_xlim(0, par.N - 1)
    ax2.set_xlabel(L["t"])
    ax2.set_ylabel(L["v"])
    ax2.set_title(L["b"].format(i=i_sel + 1), loc="left", color=TINTA2)
    ax2.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="none",
               framealpha=0.9)
    fig.tight_layout(h_pad=1.2)
    out.mkdir(parents=True, exist_ok=True)
    nombre = "fig7_reejecucion_limites"
    fig.savefig(out / f"{nombre}.pdf")
    fig.savefig(out / f"{nombre}.png")
    print("corrida", i_sel + 1, "vaciado", int(vac.sum()), "peor que SCADA", int((red_c < 0).sum()))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
