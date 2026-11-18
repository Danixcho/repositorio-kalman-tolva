"""
evaluador.py  -  Modulo 4: metricas y estadistica
==================================================
Exactitud:    RMSE y MAE por corrida, despues del quemado.
Consistencia: NEES (requiere la verdad), NIS y autocorrelacion de la
              innovacion normalizada (calculables en planta).
Estadistica:  media con intervalo de confianza bootstrap; comparacion pareada
              entre dos estimadores (reduccion del cociente de medias con IC
              bootstrap pareado, mediana de la reduccion por corrida, fraccion
              de corridas ganadas y prueba de Wilcoxon).

El remuestreo bootstrap se siembra con los propios datos comparados
(_rng_de_datos): una misma comparacion produce siempre el mismo intervalo,
aunque aparezca en mas de un experimento. El argumento `rng` de resumen() y
comparar() se conserva por compatibilidad y no se usa.
"""

from __future__ import annotations

import zlib

import numpy as np
from scipy import stats


def rmse(est: np.ndarray, verdad: np.ndarray, q: int = 0) -> np.ndarray:
    """RMSE por corrida sobre los pasos k >= q. Formas (M, N) -> (M,)."""
    err = np.atleast_2d(est)[:, q:] - np.atleast_2d(verdad)[:, q:]
    return np.sqrt(np.mean(err ** 2, axis=1))


def mae(est: np.ndarray, verdad: np.ndarray, q: int = 0) -> np.ndarray:
    err = np.atleast_2d(est)[:, q:] - np.atleast_2d(verdad)[:, q:]
    return np.mean(np.abs(err), axis=1)


def nees(err: np.ndarray, P: np.ndarray) -> np.ndarray:
    """NEES por corrida y paso: err (M, N, 2), P (N, 2, 2) -> (M, N).
    Valor esperado para un filtro consistente: 2 (dimension del estado)."""
    Pinv = np.linalg.inv(P)
    return np.einsum("mni,nij,mnj->mn", err, Pinv, err)


def nis(nu: np.ndarray, S: np.ndarray) -> np.ndarray:
    """NIS por corrida y paso: nu (M, N), S (N,) -> (M, N). Valor esperado: 1."""
    return nu ** 2 / np.asarray(S)[None, :]


def autocorrelacion(x: np.ndarray, lag: int = 1) -> np.ndarray:
    """Autocorrelacion muestral de rezago `lag` de cada fila. (M, n) -> (M,)."""
    x = np.atleast_2d(x)
    xc = x - x.mean(axis=1, keepdims=True)
    num = np.sum(xc[:, lag:] * xc[:, :-lag], axis=1)
    den = np.sum(xc ** 2, axis=1)
    return num / den


def _rng_de_datos(*arreglos) -> np.random.Generator:
    """Generador sembrado con el contenido de los datos (CRC32)."""
    h = 0
    for a in arreglos:
        h = zlib.crc32(np.ascontiguousarray(np.asarray(a, dtype=float)).tobytes(), h)
    return np.random.default_rng(h)


def resumen(x: np.ndarray, rng: np.random.Generator | None = None, B: int = 2000) -> dict:
    """Media con IC 95 % bootstrap percentil."""
    x = np.asarray(x, dtype=float)
    g = _rng_de_datos(x)
    idx = g.integers(0, len(x), size=(B, len(x)))
    medias = x[idx].mean(axis=1)
    lo, hi = np.percentile(medias, [2.5, 97.5])
    return {"media": float(x.mean()), "ic_inf": float(lo), "ic_sup": float(hi),
            "mediana": float(np.median(x)), "n": int(len(x))}


def comparar(a: np.ndarray, b: np.ndarray, rng: np.random.Generator | None = None,
             B: int = 2000) -> dict:
    """Compara el estimador a (filtro) con el b (referencia) en las mismas corridas.

    reduccion    1 - media(a) / media(b): positiva si el filtro tiene menor error medio
    red_ic_*     IC 95 % bootstrap pareado (se remuestrean corridas, conservando el par)
    red_mediana  mediana de 1 - a/b por corrida: la corrida tipica
    gana_filtro  fraccion de corridas con a < b
    p_wilcoxon   prueba de rangos con signo, pareada, bilateral
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    g = _rng_de_datos(a, b)
    idx = g.integers(0, len(a), size=(B, len(a)))
    red_b = 1.0 - a[idx].mean(axis=1) / b[idx].mean(axis=1)
    lo, hi = np.percentile(red_b, [2.5, 97.5])
    dif = a - b
    p = float(stats.wilcoxon(a, b).pvalue) if np.any(dif != 0) else 1.0
    return {"reduccion": float(1.0 - a.mean() / b.mean()),
            "red_ic_inf": float(lo), "red_ic_sup": float(hi),
            "red_mediana": float(np.median(1.0 - a / b)),
            "gana_filtro": float(np.mean(a < b)),
            "p_wilcoxon": p, "n": int(len(a))}


# ------------------------------------------------------------------ alarma (OE6)
def media_movil_causal(Z: np.ndarray, L: int) -> np.ndarray:
    """Media de las ultimas L columnas de cada fila. Las primeras L - 1
    columnas, sin ventana completa, quedan en NaN."""
    Z = np.atleast_2d(Z)
    C = np.concatenate([np.zeros((Z.shape[0], 1)), np.cumsum(Z, axis=1)], axis=1)
    out = np.full(Z.shape, np.nan)
    out[:, L - 1:] = (C[:, L:] - C[:, :-L]) / L
    return out


def _dilatar(B: np.ndarray, atras: int, adelante: int) -> np.ndarray:
    """Para cada fila, marca k si hay algun True en [k - atras, k + adelante]."""
    M, N = B.shape
    C = np.concatenate([np.zeros((M, 1), int), np.cumsum(B, axis=1)], axis=1)
    k = np.arange(N)
    ini = np.clip(k - atras, 0, N)
    fin = np.clip(k + adelante + 1, 0, N)
    return (C[:, fin] - C[:, ini]) > 0


def _episodios(A: np.ndarray, separacion: int) -> list[list[tuple[int, int]]]:
    """Episodios de alarma de cada fila: intervalos [ini, fin) con alarma
    continua; dos episodios separados por menos de `separacion` pasos se unen."""
    res = []
    for fila in A:
        d = np.diff(np.concatenate([[0], fila.astype(int), [0]]))
        ini, fin = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        ep: list[tuple[int, int]] = []
        for a, b in zip(ini, fin):
            if ep and a - ep[-1][1] < separacion:
                ep[-1] = (ep[-1][0], b)
            else:
                ep.append((a, b))
        res.append(ep)
    return res


def diagnostico_alarma(NIS: np.ndarray, NEES: np.ndarray, q: int, L: int, umbral: float,
                       L_nees: int, umbral_nees: float, separacion: int, dt: float = 1.0) -> dict:
    """Criterio de alarma de la Seccion 13.8 del informe, con el conteo de
    falsas alarmas definido de antemano (las ventanas del NIS se superponen):

    - alarma[k]: NIS medio de las ultimas L innovaciones sobre `umbral`.
    - perdida[k]: NEES medio de los ultimos L_nees pasos sobre `umbral_nees`
      (referencia que requiere la verdad; solo la usa el evaluador).
    - Instante sin perdida: no hay perdida en [k - L, k + L]. El margen de una
      ventana a cada lado evita contar como falsa una alarma que anticipa o
      prolonga una perdida real.
    - Tasa de falsas alarmas (meta <= 1 %): fraccion de instantes sin perdida
      con alarma activa. Es la cantidad que controla el percentil del umbral:
      con un filtro consistente, cada instante supera el umbral con
      probabilidad 1 - p_alarma, aunque las ventanas se superpongan.
    - Episodios falsos por hora: episodios de alarma (unidos si los separa menos
      de `separacion`) que no tocan ningun instante con perdida +-L, divididos
      por las horas sin perdida evaluadas.
    - Fraccion de corridas con al menos una falsa alarma: se informa, pero no es
      la meta, porque en una hora incluso un filtro ideal la supera a menudo.
    - Deteccion: fraccion de instantes con perdida en que hay alarma en el mismo
      instante o en los L pasos siguientes.
    Todas las cantidades se calculan desde el paso q (quemado)."""
    a = media_movil_causal(NIS, L)[:, q:] > umbral
    p = media_movil_causal(NEES, L_nees)[:, q:] > umbral_nees
    cerca = _dilatar(p, L, L)
    limpio = ~cerca
    n_limpio = int(limpio.sum())
    fa_inst = float(a[limpio].mean()) if n_limpio else float("nan")
    eps = _episodios(a, separacion)
    falsos = 0
    for m, ep in enumerate(eps):
        for ini, fin in ep:
            if not cerca[m, ini:fin].any():
                falsos += 1
    horas = n_limpio * dt / 3600.0
    fa_corr = float(np.mean([(a[m] & limpio[m]).any() for m in range(a.shape[0])]))
    n_perd = int(p.sum())
    if n_perd:
        prox = _dilatar(a, 0, L)            # alarma en [k, k + L]
        det = float(prox[p].mean())
    else:
        det = float("nan")
    return {"falsas_alarmas_instantes": fa_inst,
            "episodios_falsos_por_hora": float(falsos / horas) if horas > 0 else float("nan"),
            "corridas_con_falsa_alarma": fa_corr,
            "fraccion_instantes_con_perdida": float(p.mean()),
            "deteccion_instantes_con_perdida": det,
            "fraccion_instantes_con_alarma": float(a.mean())}


def retardo_deteccion(NIS: np.ndarray, L: int, umbral: float, inicio: np.ndarray,
                      horizonte: int) -> dict:
    """Retardo entre el inicio de un mecanismo (paso `inicio[m]` de cada
    corrida; NaN si no ocurre) y la primera alarma desde ese paso, dentro de
    `horizonte` pasos. Una corrida sin alarma en el horizonte no se detecta."""
    a = media_movil_causal(NIS, L) > umbral
    ret = []
    for m, k0 in enumerate(inicio):
        if not np.isfinite(k0):
            continue
        k0 = int(k0)
        idx = np.flatnonzero(a[m, k0:k0 + horizonte])
        ret.append(float(idx[0]) if idx.size else np.nan)
    r = np.array(ret, dtype=float)
    det = np.isfinite(r)
    return {"corridas": int(len(r)),
            "detectadas": float(det.mean()) if len(r) else float("nan"),
            "retardo_mediano_s": float(np.median(r[det])) if det.any() else None,
            "retardo_p90_s": float(np.percentile(r[det], 90)) if det.any() else None,
            "horizonte_s": horizonte}
