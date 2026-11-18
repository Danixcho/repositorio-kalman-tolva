"""
reejecucion_limites.py
======================
Re-ejecucion del experimento del anteproyecto con el modelo corregido
(observacion prioritaria de la evaluacion diagnostica para la Sumativa 1):

  1. Ecuaciones y codigo coinciden: el ruido de proceso sobre el volumen (w1)
     aparece en ambos.
  2. El volumen respeta los limites fisicos de la tolva: 0 <= V <= V_max.
     - La extraccion efectiva se satura con el material disponible:
           e_k = min(e_cap_k, V_k/dt + u_k)
       (el chancador no puede extraer mineral que no hay: si la tolva se vacia,
       queda en vacio).
     - La descarga efectiva se limita por la capacidad: el camion no puede
       descargar mas de lo que cabe; el SCADA registra la descarga efectiva.
     - La capacidad de extraccion e_cap_k = max(0, -c_k), con c_k la caminata
       aleatoria original de la tasa (Q22), de modo que la extraccion nunca es
       negativa.

Todo lo demas se mantiene IGUAL que en el anteproyecto: parametros, semilla 42,
M = 50, N = 1000, mismas secuencias aleatorias por corrida (comparacion
pareada), mismas ventanas de camion y el MISMO filtro lineal, que no conoce los
limites. Por eso este experimento responde: "que queda del 89,57 % cuando el
proceso simulado deja de coincidir exactamente con el modelo del filtro".

V_max = 450 m^3 es un supuesto de diseno, el mismo de la planta del bloque B.

Uso:  python reejecucion_limites.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from modelo_tolva import ParametrosTolva, tasa_por_diferencias_finitas
from nucleo_kalman import FiltroKalman

V_MAX = 450.0  # [m^3] capacidad de la tolva (supuesto de diseno, igual al bloque B)


# --------------------------------------------------------------------------- #
# Planta: original (sin limites) y corregida (con limites)
# --------------------------------------------------------------------------- #
def generar(par: ParametrosTolva, rng: np.random.Generator, limites: bool):
    """Genera una corrida. Consume los numeros aleatorios en el mismo orden que
    el anteproyecto (w: 2 normales, v: 1 normal por paso), de modo que ambas
    versiones comparten exactamente el mismo ruido."""
    u_prog = par.perfil_control()
    L_Q = np.linalg.cholesky(par.Q)
    sR = float(np.sqrt(par.R[0, 0]))

    V, c = par.V0, par.Vdot0           # c: tasa (anteproyecto) / -capacidad (corregido)
    V_real = np.zeros(par.N)
    tasa_real = np.zeros(par.N)        # tasa neta sin descarga = -extraccion efectiva
    u_ef = np.zeros(par.N)
    y = np.zeros(par.N)
    vacio = np.zeros(par.N, dtype=bool)
    lleno = np.zeros(par.N, dtype=bool)

    for k in range(par.N):
        w = (L_Q @ rng.standard_normal((2, 1))).ravel()
        if not limites:
            # Modelo del anteproyecto: x_{k+1} = A x_k + B u_k + w_k
            V = V + par.dt * c + par.dt * u_prog[k] + w[0]
            c = c + w[1]
            V_real[k], tasa_real[k], u_ef[k] = V, c, u_prog[k]
        else:
            e_cap = max(0.0, -c)
            # descarga efectiva: no supera lo que cabe (con la extraccion del paso)
            u_k = min(u_prog[k], max(0.0, (V_MAX - V) / par.dt + e_cap))
            # extraccion efectiva: no supera el material disponible
            e = min(e_cap, V / par.dt + u_k)
            # vacio: extraccion saturada por falta de material (el chancador
            # extrae menos que su capacidad porque la tolva no tiene mineral)
            vacio[k] = e < e_cap - 1e-9
            lleno[k] = u_k < u_prog[k] - 1e-9
            V = V + par.dt * (u_k - e) + w[0]
            V = min(max(V, 0.0), V_MAX)
            c = c + w[1]
            V_real[k], tasa_real[k], u_ef[k] = V, -e, u_k
        y[k] = V_real[k] + rng.normal(0.0, sR)
    return V_real, tasa_real, u_ef, y, vacio, lleno


def filtrar(par: ParametrosTolva, y, u):
    """Filtro lineal del anteproyecto (sin conocimiento de los limites).
    Devuelve estimaciones y NIS por paso."""
    f = FiltroKalman(par.A, par.B, par.H, par.Q, par.R, par.x0_filtro, par.P0)
    xe = np.zeros((par.N, 2))
    nis = np.zeros(par.N)
    for k in range(par.N):
        f.prediccion(np.array([[u[k]]]))
        S = float((f.H @ f.P @ f.H.T + f.R)[0, 0])
        nu = float(y[k] - (f.H @ f.x)[0, 0])
        nis[k] = nu * nu / S
        xe[k] = f.correccion(y[k]).ravel()
    return xe, nis


def pendiente_mc(y, u, dt, W):
    """Linea base con la misma informacion: pendiente por minimos cuadrados de
    las ultimas W lecturas, descontando el volumen descargado (conocido)."""
    z = y - np.cumsum(u) * dt
    est = np.zeros(len(z))
    for k in range(len(z)):
        a = max(0, k - W + 1)
        t = np.arange(a, k + 1)
        if len(t) < 2:
            continue
        tt = t - t.mean()
        est[k] = np.dot(tt, z[a:k + 1] - z[a:k + 1].mean()) / np.dot(tt, tt)
    return est


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mse(a, b):
    return float(np.mean((a - b) ** 2))


# --------------------------------------------------------------------------- #
def experimento(par: ParametrosTolva, limites: bool, W_ls=(10, 15, 20, 25, 30, 40, 50, 60, 80, 100)):
    hijas = np.random.SeedSequence(par.semilla).spawn(par.M)
    filas = []
    for h in hijas:
        rng = np.random.default_rng(h)
        V, tasa, u, y, vacio, lleno = generar(par, rng, limites)
        xe, nis = filtrar(par, y, u)
        df = tasa_por_diferencias_finitas(y, par.dt)
        fila = dict(
            mse_scada=mse(V, y), mse_kf=mse(V, xe[:, 0]),
            rmse_scada=rmse(V, y), rmse_kf=rmse(V, xe[:, 0]),
            rmse_tasa_kf=rmse(tasa, xe[:, 1]), rmse_tasa_df=rmse(tasa, df),
            nis=float(np.mean(nis)),
            frac_vacio=float(np.mean(vacio)), frac_lleno=float(np.mean(lleno)),
            v_min=float(V.min()), v_max=float(V.max()),
            hubo_vacio=bool(vacio.any()),
            # error del KF solo en pasos sin saturacion y con saturacion
            mse_kf_sat=mse(V[vacio], xe[vacio, 0]) if vacio.any() else np.nan,
            mse_kf_nosat=mse(V[~vacio], xe[~vacio, 0]),
            mse_scada_sat=mse(V[vacio], y[vacio]) if vacio.any() else np.nan,
            vhat_neg=float(np.mean(xe[:, 0] < 0)),
        )
        for W in W_ls:
            fila[f"rmse_tasa_ls{W}"] = rmse(tasa, pendiente_mc(y, u, par.dt, W))
        filas.append(fila)
    return filas


def resumir(filas, W_ls=(10, 15, 20, 25, 30, 40, 50, 60, 80, 100)):
    g = lambda k: np.array([f[k] for f in filas], dtype=float)
    ms, mk = g("mse_scada"), g("mse_kf")
    rs, rk = g("rmse_scada"), g("rmse_kf")
    d = rs - rk
    t = stats.ttest_rel(rs, rk, alternative="greater")
    sw = stats.shapiro(d)
    wx = stats.wilcoxon(rs, rk, alternative="greater")
    ls = {W: float(g(f"rmse_tasa_ls{W}").mean()) for W in W_ls}
    W_best = min(ls, key=ls.get)
    tk = float(g("rmse_tasa_kf").mean())
    # bootstrap pareado de la reduccion del MSE medio
    rng = np.random.default_rng(2026)
    boot = []
    for _ in range(5000):
        i = rng.integers(0, len(filas), len(filas))
        boot.append(100 * (1 - mk[i].mean() / ms[i].mean()))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    red_por_corrida = 100 * (1 - mk / ms)
    return dict(
        mse_scada=float(ms.mean()), mse_kf=float(mk.mean()),
        red_mse=float(100 * (1 - mk.mean() / ms.mean())),
        red_mse_ic95=[float(lo), float(hi)],
        red_mse_mediana_corrida=float(np.median(red_por_corrida)),
        red_mse_min_corrida=float(red_por_corrida.min()),
        red_mse_max_corrida=float(red_por_corrida.max()),
        corridas_kf_mejor=int(np.sum(mk < ms)),
        rmse_scada=float(rs.mean()), rmse_kf=float(rk.mean()),
        red_rmse=float(100 * (1 - rk.mean() / rs.mean())),
        t=float(t.statistic), p_t=float(t.pvalue),
        shapiro_p=float(sw.pvalue), wilcoxon_W=float(wx.statistic), p_wilcoxon=float(wx.pvalue),
        tasa_kf=tk, tasa_df=float(g("rmse_tasa_df").mean()),
        red_tasa_df=float(100 * (1 - tk / g("rmse_tasa_df").mean())),
        tasa_ls=ls, W_ls_mejor=int(W_best), tasa_ls_mejor=ls[W_best],
        red_tasa_ls=float(100 * (1 - tk / ls[W_best])),
        nis_medio=float(g("nis").mean()),
        corridas_con_vacio=int(sum(f["hubo_vacio"] for f in filas)),
        frac_vacio_media=float(g("frac_vacio").mean()),
        frac_lleno_media=float(g("frac_lleno").mean()),
        v_min=float(g("v_min").min()), v_max=float(g("v_max").max()),
        mse_kf_en_vacio=float(np.nanmean(g("mse_kf_sat"))),
        mse_scada_en_vacio=float(np.nanmean(g("mse_scada_sat"))),
        mse_kf_sin_vacio=float(g("mse_kf_nosat").mean()),
        frac_vhat_negativo=float(g("vhat_neg").mean()),
    )


def main() -> int:
    par = ParametrosTolva()
    out = {}
    for nombre, lim in (("anteproyecto_sin_limites", False), ("corregido_con_limites", True)):
        filas = experimento(par, lim)
        out[nombre] = resumir(filas)
        out[nombre + "_por_corrida"] = filas
    out["V_max"] = V_MAX
    out["parametros"] = dict(M=par.M, N=par.N, semilla=par.semilla, Q=[par.q_volumen, par.q_tasa],
                             R=par.r_sensor)
    Path("resultados").mkdir(exist_ok=True)
    with open("resultados/reejecucion_limites.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    for nombre in ("anteproyecto_sin_limites", "corregido_con_limites"):
        r = out[nombre]
        print(f"\n== {nombre} ==")
        for k, v in r.items():
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
