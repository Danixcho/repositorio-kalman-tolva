"""
verificacion_cierre_s3.py  -  Verificacion de cierre de la Sumativa 3
====================================================================
Reproduce, con las mismas semillas que main.py, los analisis posteriores que el
informe y el articulo declaran como tales:

  1. Filtro ideal (proceso = modelo del filtro): fraccion de instantes que la
     referencia de perdida preespecificada (NEES medio de 60 s sobre
     chi2_0.99(120)/60) cuenta como perdida, y percentil 99 empirico de esa
     media, que define la referencia calibrada de OE6.
  2. B0 con la referencia preespecificada y con la calibrada; linea de azar de
     la deteccion por corrida (ventanas de 60 y 600 s).
  3. Variantes de OE7: recorte secuencial en la salida del filtro, y volumen
     recortado a [0, V_max] realimentado con la tasa saturada en la salida;
     comparacion con la regresion local recortada a las mismas restricciones y
     confirmacion en un lote independiente (semilla maestra 2027).
  4. Estadistica descriptiva de los datos de B0; RMSE, MAE y sesgo de cada
     estimador; tiempos de ejecucion.

Escribe resultados/verificacion_cierre_s3.json y las tablas y valores LaTeX en
resultados/tex_s3/ (es y en). No modifica resultados.json.

Uso:  python3 verificacion_cierre_s3.py
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

import experimentos as EX
from estimador import FiltroKalman
from evaluador import (comparar, diagnostico_alarma, mae, media_movil_causal, nees, nis,
                       resumen, retardo_deteccion, rmse)
from experimentos import regresion_local
from parametros import ParametrosExperimento, ParametrosProceso, ParametrosSensor, estimador_nominal
from sensor import medir_desde_eps

RAIZ = Path(__file__).parent
CLAVE_IDEAL = 97      # flujo propio del filtro ideal (no usado por main.py)
CLAVE_BOOT = 95       # mismo flujo del IC de F que oe7_restricciones.py


def main() -> int:
    R0 = json.loads((RAIZ / "resultados" / "resultados.json").read_text(encoding="utf-8"))["resultados"]
    pp, ps0, pexp = ParametrosProceso(), ParametrosSensor(), ParametrosExperimento()
    dt, q = pp.dt, pexp.quemado
    pe = estimador_nominal(pp, ps0)
    M = int(R0["M_usado"]); pexp = replace(pexp, M=M)
    AL = R0["alarma_config"]; W0 = R0["E2"]["ventanas"]
    base = EX.generar_lote(pp, pexp, "BASE", EX.PRUEBA, M)
    Y0 = medir_desde_eps(base.V, base.D, base.eps, ps0, dt)
    est0, kf0 = EX.estimar_todo(base, Y0, pe, W0, dt)
    con = base.vacia > 0
    Vt = np.stack([base.V, base.E], -1)
    NE0 = nees(Vt - kf0.x, kf0.P); NIS0 = nis(kf0.nu, kf0.S)

    def diag(NIS, NE, un, sel=None):
        if sel is not None:
            NIS, NE = NIS[sel], NE[sel]
        return diagnostico_alarma(NIS, NE, q, AL["L"], AL["umbral"], AL["L_nees"], un, AL["separacion"])

    d_pre = diag(NIS0, NE0, AL["umbral_nees"])
    # ---- 1. filtro ideal
    rng = np.random.default_rng(np.random.SeedSequence(entropy=pexp.semilla_maestra, spawn_key=(CLAVE_IDEAL,)))
    A_, B_, Q_, Rv = pe.A, pe.B, pe.Q, float(pe.R)
    N = pp.N; U = base.U
    x = rng.multivariate_normal(pe.x0, pe.P0, size=M)
    X = np.empty((M, N, 2)); Yi = np.empty((M, N))
    Wn = rng.multivariate_normal(np.zeros(2), Q_, size=(N, M))
    for k in range(N):
        if k > 0:
            x = x @ A_.T + U[:, k - 1, None] * B_[None, :] + Wn[k]
        X[:, k] = x
        Yi[:, k] = x[:, 0] + np.sqrt(Rv) * rng.standard_normal(M)
    kfi = FiltroKalman(pe).filtrar(Yi, U)
    NEi = nees(X - kfi.x, kfi.P); NISi = nis(kfi.nu, kfi.S)
    mm_i = media_movil_causal(NEi, AL["L_nees"])[:, q:]
    ev = (X - kfi.x)[:, q:, 0]
    ac1 = float(np.mean([np.corrcoef(r[:-1], r[1:])[0, 1] for r in ev]))
    p99 = float(np.percentile(mm_i, 99))
    ideal = {"nees_medio": float(NEi[:, q:].mean()), "nis_medio": float(NISi[:, q:].mean()),
             "frac_sobre_ref_preregistrada": float((mm_i > AL["umbral_nees"]).mean()),
             "p99_nees60": p99, "autocorr_lag1_error_V": ac1,
             "alarma": diag(NISi, NEi, AL["umbral_nees"]), "alarma_calibrada": diag(NISi, NEi, p99)}
    # ---- 2. B0 con las dos referencias y linea de azar
    d_cal, d_cal_con, d_cal_sin = diag(NIS0, NE0, p99), diag(NIS0, NE0, p99, con), diag(NIS0, NE0, p99, ~con)
    d_pre_con, d_pre_sin = diag(NIS0, NE0, AL["umbral_nees"], con), diag(NIS0, NE0, AL["umbral_nees"], ~con)
    sat0 = (base.Ecap - base.E) > 1e-12
    ini_vac = np.array([float(np.flatnonzero(sat0[m, q:])[0] + q) if sat0[m, q:].any() else np.nan
                        for m in range(M)])

    def azar(NIS, h, sel=None):
        a = media_movil_causal(NIS, AL["L"]) > AL["umbral"]
        if sel is not None:
            a = a[sel]
        c = np.concatenate([np.zeros((a.shape[0], 1)), np.cumsum(a, 1)], 1)
        k0 = np.arange(q, N - h)
        return float(((c[:, k0 + h] - c[:, k0]) > 0).mean())

    det = {h: retardo_deteccion(NIS0, AL["L"], AL["umbral"], ini_vac, h) for h in (60, 600)}
    az = {h: {"ideal": azar(NISi, h), "B0_sin_vaciado": azar(NIS0, h, ~con)} for h in (60, 600)}

    # ---- 3. OE7: variantes
    def filtrar_V_realim(Y, Uu):
        Mm, Nn = Y.shape
        K, S, P, _ = FiltroKalman(pe).covarianzas(Nn)
        xx = np.empty((Mm, Nn, 2)); nu = np.empty((Mm, Nn)); xp = np.tile(pe.x0, (Mm, 1))
        for k in range(Nn):
            if k > 0:
                xp = xx[:, k - 1] @ A_.T + Uu[:, k - 1, None] * B_[None, :]
            nu[:, k] = Y[:, k] - xp[:, 0]
            xu = xp + nu[:, k, None] * K[k][None, :]
            xu[:, 0] = np.clip(xu[:, 0], 0, pp.V_max)
            xx[:, k] = xu
        return xx, nu, S, P

    def variantes(lote, Y, kfx):
        Vc = np.clip(kfx[..., 0], 0, pp.V_max)
        xr, nur, Sr, _ = filtrar_V_realim(Y, lote.U)
        return {"recorte_salida": (Vc, np.minimum(kfx[..., 1], Vc / dt + lote.U)),
                "realim_V_satura_e": (xr[..., 0], np.minimum(xr[..., 1], xr[..., 0] / dt + lote.U))}, (nur, Sr)

    rl = {v: rmse(est0[v]["regresion_local"], Vt[..., j], q) for j, v in enumerate("Ve")}
    kf = {v: rmse(kf0.x[..., j], Vt[..., j], q) for j, v in enumerate("Ve")}
    V_rlc = np.clip(est0["V"]["regresion_local"], 0, pp.V_max)
    e_rlc = np.minimum(est0["e"]["regresion_local"], V_rlc / dt + base.U)
    rlc = {"V": rmse(V_rlc, base.V, q), "e": rmse(e_rlc, base.E, q)}
    r0 = {v: 1 - kf[v][con].mean() / rl[v][con].mean() for v in kf}
    abl = EX.generar_lote(replace(pp, saturacion=False), pexp, "BASE", EX.PRUEBA, M)
    Ya = medir_desde_eps(abl.V, abl.D, abl.eps, ps0, dt)
    est_a, _ = EX.estimar_todo(abl, Ya, pe, W0, dt)
    kf_abl = {v: rmse(est_a[v]["kalman"], (abl.V if v == "V" else abl.E), q) for v in "Ve"}
    rl_abl = {v: rmse(est_a[v]["regresion_local"], (abl.V if v == "V" else abl.E), q) for v in "Ve"}
    rab = {v: 1 - kf_abl[v][con].mean() / rl_abl[v][con].mean() for v in "Ve"}
    for v in "Ve":
        assert abs(rab[v] - R0["E2c"]["con_vaciado"][v]["kf_vs_rl"]["reduccion"]) < 1e-12
    var, (nur, Sr) = variantes(base, Y0, kf0.x)
    g = np.random.default_rng(np.random.SeedSequence(entropy=pexp.semilla_maestra, spawn_key=(CLAVE_BOOT,)))
    idx_con = np.flatnonzero(con); boot = g.integers(0, idx_con.size, size=(2000, idx_con.size))
    res7 = {}
    for n, (Vv, ee) in var.items():
        rc = {"V": rmse(Vv, base.V, q), "e": rmse(ee, base.E, q)}
        d = {}
        for v in "Ve":
            c = comparar(rc[v][con], rl[v][con]); r_c = c["reduccion"]
            Fb = []
            for ii in boot:
                s = idx_con[ii]
                a0 = 1 - kf[v][s].mean() / rl[v][s].mean(); ab = 1 - kf_abl[v][s].mean() / rl_abl[v][s].mean()
                ac = 1 - rc[v][s].mean() / rl[v][s].mean()
                Fb.append((ac - a0) / (ab - a0))
            lo, hi = np.percentile(Fb, [2.5, 97.5])
            d[v] = {"rl": c, "F": (r_c - r0[v]) / (rab[v] - r0[v]), "F_lo": float(lo), "F_hi": float(hi),
                    "rlc": comparar(rc[v][con], rlc[v][con]), "rl_sin": comparar(rc[v][~con], rl[v][~con])}
        NEv = nees(Vt - np.stack([Vv, ee], -1), kf0.P)[:, q:]
        d["nees_con"] = float(NEv[con].mean()); d["nees_sin"] = float(NEv[~con].mean())
        res7[n] = d
    Vv, ee = var["realim_V_satura_e"]
    NISr = nis(nur, Sr)
    al_var = diagnostico_alarma(NISr, nees(Vt - np.stack([Vv, ee], -1), kf0.P), q, AL["L"], AL["umbral"],
                                AL["L_nees"], p99, AL["separacion"])
    det_var = retardo_deteccion(NISr, AL["L"], AL["umbral"], ini_vac, 600)
    # confirmacion en un lote independiente
    conf = {}
    for sem in (2027,):
        b2 = EX.generar_lote(pp, replace(pexp, semilla_maestra=sem), "BASE", EX.PRUEBA, M)
        Y2 = medir_desde_eps(b2.V, b2.D, b2.eps, ps0, dt)
        e2, k2 = EX.estimar_todo(b2, Y2, pe, W0, dt)
        c2 = b2.vacia > 0
        rl2 = {"V": rmse(e2["V"]["regresion_local"], b2.V, q), "e": rmse(e2["e"]["regresion_local"], b2.E, q)}
        Vr2 = np.clip(e2["V"]["regresion_local"], 0, pp.V_max)
        rlc2 = {"V": rmse(Vr2, b2.V, q), "e": rmse(np.minimum(e2["e"]["regresion_local"], Vr2 / dt + b2.U), b2.E, q)}
        kf2 = {"V": rmse(k2.x[..., 0], b2.V, q), "e": rmse(k2.x[..., 1], b2.E, q)}
        v2, _ = variantes(b2, Y2, k2.x)
        d = {"semilla": sem, "con_vaciado": int(c2.sum()),
             "kf_vs_rl_sin": {v: comparar(kf2[v][~c2], rl2[v][~c2])["reduccion"] for v in "Ve"},
             "kf_vs_rl_con": {v: comparar(kf2[v][c2], rl2[v][c2])["reduccion"] for v in "Ve"}}
        for n in ("recorte_salida", "realim_V_satura_e"):
            Vw, ew = v2[n]
            rc = {"V": rmse(Vw, b2.V, q), "e": rmse(ew, b2.E, q)}
            d[n] = {v: comparar(rc[v][c2], rlc2[v][c2]) for v in "Ve"}
            d[n]["nees_con"] = float(nees(np.stack([b2.V, b2.E], -1) - np.stack([Vw, ew], -1), k2.P)[:, q:][c2].mean())
        conf[sem] = d

    # ---- 4. descriptiva, metricas y tiempos
    def dsc(x):
        x = np.asarray(x, float).ravel()
        return {"media": x.mean(), "de": x.std(ddof=1), "min": x.min(), "p5": np.percentile(x, 5),
                "p50": np.median(x), "p95": np.percentile(x, 95), "max": x.max()}
    sl = (slice(None), slice(q, None))
    Dm = base.D[sl].astype(bool)
    err_med = (Y0 - base.V)[sl]
    desc = {"V": dsc(base.V[sl]), "e": dsc(base.E[sl]), "u_en_descarga": dsc(base.U[sl][Dm]),
            "error_medicion": dsc(err_med), "frac_tiempo_vacia": float((base.V[sl] <= 1e-9).mean()),
            "frac_tiempo_llena": float((base.V[sl] >= pp.V_max - 1e-9).mean()),
            "frac_tiempo_saturada": float(sat0[sl].mean()), "frac_tiempo_descargando": float(Dm.mean()),
            "camiones_por_corrida": dsc(base.camiones), "corridas_con_vaciado": int(con.sum()),
            "pasos_vacia_en_corridas_con_vaciado": dsc(base.vacia[con]),
            "autocorr_lag1_error_medicion": float(np.mean([np.corrcoef(r[:-1], r[1:])[0, 1] for r in (Y0 - base.V)[:, q:]]))}
    met = {}
    for j, v in enumerate("Ve"):
        tr = Vt[..., j]
        cands = dict(est0[v])
        cands["kalman_realim_V_satura_e"] = var["realim_V_satura_e"][j]
        cands["regresion_local_recortada"] = V_rlc if v == "V" else e_rlc
        for n, X_ in cands.items():
            r = rmse(X_, tr, q); a = mae(X_, tr, q); s = (X_ - tr)[:, q:].mean(1)
            met[f"{v}:{n}"] = {"rmse_media": r.mean(), "rmse_de": r.std(ddof=1), "mae_media": a.mean(),
                               "mae_de": a.std(ddof=1), "sesgo_media": s.mean(), "sesgo_de": s.std(ddof=1),
                               "rmse_ic": resumen(r)}
    tt = {}
    for nombre, f in (("kalman", lambda: FiltroKalman(pe).filtrar(Y0, base.U)),
                      ("regresion_local_W", lambda: regresion_local(Y0, base.U, dt, W0["rl_V"])),
                      ("realim_V_satura_e", lambda: filtrar_V_realim(Y0, base.U))):
        ts = []
        for _ in range(3):
            t1 = time.perf_counter(); f(); ts.append(time.perf_counter() - t1)
        tt[nombre] = {"s_lote": min(ts), "us_por_paso_y_corrida": 1e6 * min(ts) / (M * pp.N)}

    out = {"ideal": ideal, "B0_pre": d_pre, "B0_pre_con": d_pre_con, "B0_pre_sin": d_pre_sin,
           "B0_cal": d_cal, "B0_cal_con": d_cal_con, "B0_cal_sin": d_cal_sin, "det_vaciado": det, "azar": az,
           "oe7_variantes": res7, "r0": r0, "r_abl": rab, "alarma_variante": al_var,
           "det_vaciado_variante": det_var, "confirmacion": conf, "descriptiva_B0": desc,
           "metricas_B0": met, "tiempos": tt,
           "rendimiento_en_linea": json.loads((RAIZ / "resultados" / "rendimiento.json").read_text())}
    (RAIZ / "resultados" / "verificacion_cierre_s3.json").write_text(
        json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"filtro ideal: {100*ideal['frac_sobre_ref_preregistrada']:.1f} % sobre la referencia; p99 {p99:.2f}")
    print(f"B0 calibrada: perdida {100*d_cal['fraccion_instantes_con_perdida']:.1f} %, deteccion "
          f"{100*d_cal['deteccion_instantes_con_perdida']:.1f} %, falsas alarmas {100*d_cal['falsas_alarmas_instantes']:.2f} %")
    for n in res7:
        print(n, {v: round(100 * res7[n][v]["rlc"]["reduccion"], 1) for v in "Ve"}, "NEES", round(res7[n]["nees_con"], 2))
    print("confirmacion 2027:", {v: round(100 * conf[2027]["realim_V_satura_e"][v]["reduccion"], 1) for v in "Ve"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
