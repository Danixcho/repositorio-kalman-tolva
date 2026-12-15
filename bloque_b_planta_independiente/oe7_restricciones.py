"""
oe7_restricciones.py  -  OE7: filtro con restricciones de estado en B0
=====================================================================
Reproduce el lote de prueba de B0 con las mismas semillas que main.py, aplica
la proyeccion de restricciones.py y mide, en el volumen y en la tasa por
separado, la fraccion de la perdida frente a la regresion local que recupera en
las corridas en que la tolva se vacia:

    F = (r_c - r_0) / (r_abl - r_0)

  r_0    reduccion del RMSE del filtro sin restricciones frente a la regresion
         local en esas corridas;
  r_abl  la misma reduccion con la saturacion desactivada en la planta
         (ablacion E2c), tomada como recuperacion completa;
  r_c    la del filtro con restricciones.

Variantes:
  proy_Ve         0 <= V <= V_max y e <= V/dt + u, proyeccion de la salida
                  (variante principal, la del plan del informe);
  proy_V          solo 0 <= V <= V_max, proyeccion de la salida;
  proy_Ve_realim  las dos restricciones, con la estimacion proyectada
                  realimentada al filtro.

Lee de resultados/resultados.json el M fijado por el piloto, las ventanas y la
configuracion de la alarma, y comprueba que reproduce r_0 y r_abl. No modifica
resultados.json: escribe oe7_restricciones.json.

Uso:  python3 oe7_restricciones.py [--salida DIR]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

import experimentos as EX
from evaluador import comparar, diagnostico_alarma, nees, nis, rmse
from main import guardar_json
from parametros import ParametrosExperimento, ParametrosProceso, ParametrosSensor, estimador_nominal
from restricciones import filtrar_realimentado, proyectar_salida
from sensor import medir_desde_eps

RAIZ = Path(__file__).parent
VARIANTES = (("proy_Ve", "V+e", "salida"),
             ("proy_V", "V", "salida"),
             ("proy_Ve_realim", "V+e", "realimentada"))
PRINCIPAL = "proy_Ve"
B_BOOT = 2000
CLAVE_BOOT = 95          # flujo aleatorio propio para el IC de F (no usado por main.py)


def _red(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - a.mean() / b.mean())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="OE7: filtro con restricciones en B0")
    ap.add_argument("--salida", type=Path, default=RAIZ / "resultados")
    args = ap.parse_args(argv)
    args.salida.mkdir(parents=True, exist_ok=True)

    pp, ps0, pexp = ParametrosProceso(), ParametrosSensor(), ParametrosExperimento()
    dt, q = pp.dt, pexp.quemado
    pe = estimador_nominal(pp, ps0)
    R0 = json.loads((RAIZ / "resultados" / "resultados.json").read_text(encoding="utf-8"))["resultados"]
    M = int(R0["M_usado"])
    pexp = replace(pexp, M=M)
    AL = R0["alarma_config"]

    # Lote de calibracion: ventana de la regresion local (igual que main.py)
    cal = EX.generar_lote(pp, pexp, "BASE", EX.CALIBRACION, pexp.M_calibracion)
    Yc = medir_desde_eps(cal.V, cal.D, cal.eps, ps0, dt)
    W0 = EX.calibrar_ventanas(cal, Yc, dt, pexp.ventanas, q)
    assert W0 == R0["E2"]["ventanas"], (W0, R0["E2"]["ventanas"])

    # Lote de prueba de B0 y ablacion de la saturacion (mismas semillas)
    base = EX.generar_lote(pp, pexp, "BASE", EX.PRUEBA, M)
    con = base.vacia > 0
    Y0 = medir_desde_eps(base.V, base.D, base.eps, ps0, dt)
    est0, kf0 = EX.estimar_todo(base, Y0, pe, W0, dt)
    abl = EX.generar_lote(replace(pp, saturacion=False), pexp, "BASE", EX.PRUEBA, M)
    Ya = medir_desde_eps(abl.V, abl.D, abl.eps, ps0, dt)
    est_a, _ = EX.estimar_todo(abl, Ya, pe, W0, dt)

    verdad = {"V": base.V, "e": base.E}
    rl = {v: rmse(est0[v]["regresion_local"], verdad[v], q) for v in ("V", "e")}
    kf = {v: rmse(est0[v]["kalman"], verdad[v], q) for v in ("V", "e")}
    va = {"V": abl.V, "e": abl.E}
    kf_abl = {v: rmse(est_a[v]["kalman"], va[v], q) for v in ("V", "e")}
    rl_abl = {v: rmse(est_a[v]["regresion_local"], va[v], q) for v in ("V", "e")}

    # Comprobacion: r_0 y r_abl reproducen resultados.json
    r0 = {v: _red(kf[v][con], rl[v][con]) for v in ("V", "e")}
    rab = {v: _red(kf_abl[v][con], rl_abl[v][con]) for v in ("V", "e")}
    for v in ("V", "e"):
        pub0 = R0["E2"]["por_vaciado"]["con_vaciado"][v]["kf_vs_rl"]["reduccion"]
        pubA = R0["E2c"]["con_vaciado"][v]["kf_vs_rl"]["reduccion"]
        assert abs(r0[v] - pub0) < 1e-12 and abs(rab[v] - pubA) < 1e-12, (v, r0[v], pub0, rab[v], pubA)

    Xs, ACT, KFR = {}, {}, {}
    for nombre, conj, modo in VARIANTES:
        if modo == "salida":
            Xs[nombre], ACT[nombre] = proyectar_salida(kf0, base.U, conj, pp.V_max, dt)
        else:
            KFR[nombre], ACT[nombre] = filtrar_realimentado(pe, Y0, base.U, conj, pp.V_max, dt)
            Xs[nombre] = KFR[nombre].x

    Vt = np.stack([base.V, base.E], axis=-1)
    g = np.random.default_rng(np.random.SeedSequence(entropy=pexp.semilla_maestra,
                                                     spawn_key=(CLAVE_BOOT,)))
    idx_con = np.flatnonzero(con)
    boot = g.integers(0, idx_con.size, size=(B_BOOT, idx_con.size))

    out = {"descripcion": "OE7: filtro con restricciones de estado en B0 (ver oe7_restricciones.py)",
           "M": M, "corridas_con_vaciado": int(con.sum()), "corridas_sin_vaciado": int((~con).sum()),
           "ventanas": W0, "principal": PRINCIPAL,
           "r0": r0, "r_abl": rab, "variantes": {}}
    for nombre, conj, modo in VARIANTES:
        X = Xs[nombre]
        rc = {"V": rmse(X[:, :, 0], base.V, q), "e": rmse(X[:, :, 1], base.E, q)}
        d = {"restricciones": conj, "modo": modo}
        for v in ("V", "e"):
            r_c = _red(rc[v][con], rl[v][con])
            F = (r_c - r0[v]) / (rab[v] - r0[v])
            Fb = []
            for ii in boot:
                sel = idx_con[ii]
                a0 = _red(kf[v][sel], rl[v][sel])
                ab = _red(kf_abl[v][sel], rl_abl[v][sel])
                ac = _red(rc[v][sel], rl[v][sel])
                Fb.append((ac - a0) / (ab - a0))
            lo, hi = np.percentile(Fb, [2.5, 97.5])
            d[v] = {"vs_rl": {"todas": comparar(rc[v], rl[v]),
                              "sin_vaciado": comparar(rc[v][~con], rl[v][~con]),
                              "con_vaciado": comparar(rc[v][con], rl[v][con])},
                    "vs_filtro_sin_restricciones_con_vaciado": comparar(rc[v][con], kf[v][con]),
                    "vs_filtro_sin_restricciones_sin_vaciado": comparar(rc[v][~con], kf[v][~con]),
                    "rmse_medio_con_vaciado": float(rc[v][con].mean()),
                    "rmse_medio_sin_vaciado": float(rc[v][~con].mean()),
                    "r_c": r_c, "F": float(F), "F_ic_inf": float(lo), "F_ic_sup": float(hi)}
        NE = nees(Vt - X, kf0.P)[:, q:]
        d["nees_medio_con_vaciado"] = float(NE[con].mean())
        d["nees_medio_sin_vaciado"] = float(NE[~con].mean())
        A = ACT[nombre][:, q:]
        d["fraccion_pasos_proyectados"] = {"con_vaciado": float(A[con].mean()),
                                           "sin_vaciado": float(A[~con].mean())}
        if nombre in KFR:          # con realimentacion cambian las innovaciones y la alarma
            kr = KFR[nombre]
            NIS_r = nis(kr.nu, kr.S)
            d["nis_medio"] = {"con_vaciado": float(NIS_r[:, q:][con].mean()),
                              "sin_vaciado": float(NIS_r[:, q:][~con].mean())}
            d["alarma"] = diagnostico_alarma(NIS_r, nees(Vt - X, kf0.P), q, AL["L"], AL["umbral"],
                                             AL["L_nees"], AL["umbral_nees"], AL["separacion"])
        out["variantes"][nombre] = d
    # Robustez: regresion local con las mismas restricciones (recorte), para que
    # la comparacion vuelva a ser con la misma informacion. No cambia F, que se
    # definio frente a la regresion local sin restricciones.
    V_rlc = np.clip(est0["V"]["regresion_local"], 0.0, pp.V_max)
    e_rlc = np.minimum(est0["e"]["regresion_local"],
                       np.clip(est0["V"]["regresion_local"], 0.0, pp.V_max) / dt + base.U)
    rlc = {"V": rmse(V_rlc, base.V, q), "e": rmse(e_rlc, base.E, q)}
    out["rl_con_restricciones"] = {
        "descripcion": "regresion local recortada a 0 <= V <= V_max y e <= V/dt + u",
        "rl_rmse_medio_con_vaciado": {v: float(rlc[v][con].mean()) for v in rlc},
        "rl_vs_rl_sin_restricciones_con_vaciado": {v: comparar(rlc[v][con], rl[v][con]) for v in rlc},
        "filtro_sin_restricciones_vs_rlc_con_vaciado": {v: comparar(kf[v][con], rlc[v][con]) for v in rlc},
        "filtro_sin_restricciones_vs_rlc_sin_vaciado": {v: comparar(kf[v][~con], rlc[v][~con]) for v in rlc},
        **{f"{n}_vs_rlc_con_vaciado": {v: comparar(rmse(Xs[n][:, :, j], verdad[v], q)[con], rlc[v][con])
                                       for v, j in (("V", 0), ("e", 1))} for n in Xs}}
    # Valores de referencia del filtro sin restricciones en las mismas corridas
    out["filtro_sin_restricciones"] = {
        v: {"rmse_medio_con_vaciado": float(kf[v][con].mean()),
            "rmse_medio_sin_vaciado": float(kf[v][~con].mean()),
            "rl_rmse_medio_con_vaciado": float(rl[v][con].mean()),
            "rl_rmse_medio_sin_vaciado": float(rl[v][~con].mean())} for v in ("V", "e")}
    out["filtro_sin_restricciones"]["nees_medio_con_vaciado"] = float(nees(Vt - kf0.x, kf0.P)[:, q:][con].mean())
    out["filtro_sin_restricciones"]["alarma"] = diagnostico_alarma(
        nis(kf0.nu, kf0.S), nees(Vt - kf0.x, kf0.P), q, AL["L"], AL["umbral"], AL["L_nees"],
        AL["umbral_nees"], AL["separacion"])
    # Valores por corrida (RMSE), para reanalisis sin repetir la simulacion
    out["por_corrida"] = {"con_vaciado": con.astype(int).tolist(),
                          "rl": {v: rl[v].tolist() for v in rl},
                          "kalman": {v: kf[v].tolist() for v in kf},
                          **{n: {v: rmse(Xs[n][:, :, j], verdad[v], q).tolist()
                                 for v, j in (("V", 0), ("e", 1))} for n in Xs}}
    guardar_json(args.salida / "oe7_restricciones.json", out)

    print(f"r0: V {100*r0['V']:+.2f} %, e {100*r0['e']:+.2f} %   r_abl: V {100*rab['V']:+.2f} %, e {100*rab['e']:+.2f} %")
    for nombre, *_ in VARIANTES:
        d = out["variantes"][nombre]
        print(f"{nombre:15s} V: r_c {100*d['V']['r_c']:+6.2f} %  F {d['V']['F']:.3f} [{d['V']['F_ic_inf']:.3f}, {d['V']['F_ic_sup']:.3f}]"
              f" | e: r_c {100*d['e']['r_c']:+6.2f} %  F {d['e']['F']:.3f} [{d['e']['F_ic_inf']:.3f}, {d['e']['F_ic_sup']:.3f}]"
              f" | sin vaciado V {100*d['V']['vs_rl']['sin_vaciado']['reduccion']:+.2f} %, e {100*d['e']['vs_rl']['sin_vaciado']['reduccion']:+.2f} %"
              f" | NEES vac {d['nees_medio_con_vaciado']:.2f}")
    print(f"Escrito {args.salida / 'oe7_restricciones.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
