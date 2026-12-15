"""
restricciones.py  -  OE7: filtro de Kalman con restricciones de estado
=====================================================================
Proyeccion de la estimacion (Simon y Chia, 2002; Simon, 2010) sobre el
conjunto admisible de la tolva:

    (1) 0 <= V <= V_max                 volumen acotado
    (2) e <= V / dt + u                 la extraccion no supera el material
                                        disponible (u: descarga del paso)

La proyeccion es la estimacion mas probable que cumple las restricciones:
minimiza (x_r - x)' P^-1 (x_r - x), con P la covarianza a posteriori. Con
las restricciones activas D x = d,

    x_r = x - P D' (D P D')^-1 (D x - d).

Con desigualdades, el conjunto activo se elige resolviendo el problema
cuadratico de forma exacta: como el estado tiene dos componentes, se evaluan
todos los conjuntos activos posibles y se elige la proyeccion factible de
menor distancia. Si la estimacion ya es factible, no cambia.

Dos usos:
  proyectar_salida      el filtro sin restricciones sigue igual y solo su
                        salida se proyecta (Simon y Chia, 2002). Las
                        innovaciones, y con ellas el NIS y la alarma, no cambian.
  filtrar_realimentado  la estimacion proyectada reemplaza a la del filtro y es
                        el punto de partida de la prediccion siguiente.
En ambos, P es la del filtro sin restricciones (la proyeccion no la modifica).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from estimador import FiltroKalman, ResultadoFiltro
from parametros import ParametrosEstimador

TOL_FACTIBLE = 1e-9


def _filas(conjunto: str, dt: float):
    """Restricciones D x <= d. 'V': 0 <= V <= V_max. 'V+e': ademas e - V/dt <= u."""
    filas = [(np.array([-1.0, 0.0]), "cero"), (np.array([1.0, 0.0]), "vmax")]
    if conjunto == "V+e":
        filas.append((np.array([-1.0 / dt, 1.0]), "u"))
    elif conjunto != "V":
        raise ValueError(f"conjunto desconocido: {conjunto}")
    return filas


def proyectar(x: np.ndarray, P: np.ndarray, u: np.ndarray, conjunto: str,
              V_max: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Proyecta x (M, 2) sobre {D x <= d} con la metrica P^-1 (P de 2 x 2).

    Devuelve (x_r, activa): x_r (M, 2) y activa (M,), verdadero donde la
    estimacion violaba alguna restriccion y fue proyectada."""
    filas = _filas(conjunto, dt)
    M = x.shape[0]
    D = np.array([f for f, _ in filas])
    d = np.empty((M, len(filas)))
    for i, (_, tipo) in enumerate(filas):
        d[:, i] = 0.0 if tipo == "cero" else (V_max if tipo == "vmax" else u)
    factible = np.all(x @ D.T - d <= TOL_FACTIBLE, axis=1)
    mejor = x.copy()
    dist_mejor = np.where(factible, 0.0, np.inf)
    if factible.all():
        return mejor, ~factible
    Pinv = np.linalg.inv(P)
    for r in (1, 2):
        for S in combinations(range(len(filas)), r):
            S = list(S)
            if set(S) == {0, 1}:           # V = 0 y V = V_max a la vez: imposible
                continue
            DS = D[S]
            G = P @ DS.T @ np.linalg.inv(DS @ P @ DS.T)
            xS = x - (x @ DS.T - d[:, S]) @ G.T
            ok = np.all(xS @ D.T - d <= 1e-7, axis=1)
            dx = xS - x
            dist = np.einsum("mi,ij,mj->m", dx, Pinv, dx)
            usar = ok & ~factible & (dist < dist_mejor)
            mejor[usar] = xS[usar]
            dist_mejor[usar] = dist[usar]
    return mejor, ~factible


def proyectar_salida(kf: ResultadoFiltro, U: np.ndarray, conjunto: str, V_max: float,
                     dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Proyecta la salida del filtro paso a paso. Devuelve x_r (M, N, 2) y la
    marca de restriccion activa (M, N)."""
    U = np.atleast_2d(U)
    M, N, _ = kf.x.shape
    xr = np.empty_like(kf.x)
    act = np.zeros((M, N), dtype=bool)
    for k in range(N):
        xr[:, k], act[:, k] = proyectar(kf.x[:, k], kf.P[k], U[:, k], conjunto, V_max, dt)
    return xr, act


def filtrar_realimentado(pe: ParametrosEstimador, Y: np.ndarray, U: np.ndarray, conjunto: str,
                         V_max: float, dt: float) -> tuple[ResultadoFiltro, np.ndarray]:
    """Filtro con la estimacion proyectada realimentada: la prediccion del paso
    siguiente parte de x_r. Mismas operaciones que FiltroKalman.filtrar."""
    Y = np.atleast_2d(Y)
    U = np.atleast_2d(U)
    M, N = Y.shape
    A, B = pe.A, pe.B
    K, S, P, P_pred = FiltroKalman(pe).covarianzas(N)
    x = np.empty((M, N, 2))
    nu = np.empty((M, N))
    act = np.zeros((M, N), dtype=bool)
    xp = np.tile(pe.x0, (M, 1))
    for k in range(N):
        if k > 0:
            xp = x[:, k - 1] @ A.T + U[:, k - 1, None] * B[None, :]
        nu[:, k] = Y[:, k] - xp[:, 0]
        xu = xp + nu[:, k, None] * K[k][None, :]
        x[:, k], act[:, k] = proyectar(xu, P[k], U[:, k], conjunto, V_max, dt)
    return ResultadoFiltro(x=x, P=P, P_pred=P_pred, nu=nu, S=S, K=K), act
