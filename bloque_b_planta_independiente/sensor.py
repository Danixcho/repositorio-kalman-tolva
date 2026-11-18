"""
sensor.py  -  Modulo 2: sensor de nivel (la medicion)
======================================================
Transforma el volumen verdadero en la medicion que recibe el estimador
(ver el informe):

    y[k] = V[k] + b[k] + sigma[k] n[k]

con tres mecanismos de discrepancia que se activan por separado:

  - Ruido coloreado: n es AR(1) con varianza marginal unitaria,
        n[k] = rho n[k-1] + sqrt(1 - rho^2) xi[k],  n[0] = xi[0].
    Con rho = 0 es ruido blanco. Mantener la varianza marginal fija aisla el
    efecto de la correlacion del de la magnitud.
  - Ruido intensificado en las descargas: sigma[k] = f_d sigma_v mientras un
    camion descarga y sigma_v en otro caso.
  - Deriva lineal: b[k] = b_N k / N.
  - Atipicos (B3): con probabilidad p en cada paso, la medicion es
        g(V[k]) + s m sigma_v, s = +-1,
    en lugar de la medicion normal (ecos falsos). Los sorteos (uniformes) se
    generan con un flujo propio y se reutilizan entre niveles de p, de modo que
    los atipicos de un nivel incluyen a los del nivel menor.
  - Area variable (B5): el sensor mide el nivel h y el SCADA lo convierte en
    volumen con el area media, g(V) = A_media h(V). En una tolva con forma de
    tronco de piramide invertido, h(V) no es proporcional a V y la medicion es
    una funcion no lineal del volumen. Con razon_area = 1, g(V) = V.

En la condicion nominal (rho = 0, f_d = 1, b_N = 0) el error es blanco,
gaussiano y de desviacion sigma_v, como supone el filtro. La salida no se acota
al rango fisico.

Las normales xi se generan una sola vez por corrida y se reutilizan en todas
las condiciones de un experimento (numeros aleatorios comunes): las
diferencias entre condiciones se deben solo a la condicion.
"""

from __future__ import annotations

import numpy as np

from parametros import ParametrosSensor


def volumen_aparente(V: np.ndarray, ps: ParametrosSensor) -> np.ndarray:
    """g(V) = A_media h(V): volumen que reporta el SCADA si convierte el nivel
    con el area media. Area lineal en la altura, de A_f (fondo) a r A_f (boca),
    con area media A_media = V_max / H:
        V(h) = A_f h + (r - 1) A_f h^2 / (2 H)."""
    if ps.razon_area == 1.0:
        return V
    H = ps.altura_tolva
    A_med = ps.V_max / H
    A_f = 2.0 * A_med / (1.0 + ps.razon_area)
    a = (ps.razon_area - 1.0) * A_f / (2.0 * H)
    Vc = np.clip(V, 0.0, None)
    h = (-A_f + np.sqrt(A_f ** 2 + 4.0 * a * Vc)) / (2.0 * a)
    return A_med * h


def medir_desde_eps(V: np.ndarray, descargando: np.ndarray, eps: np.ndarray,
                    ps: ParametrosSensor, dt: float = 1.0,
                    atip: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Transformacion determinista de las normales `eps` en la medicion y.

    V, descargando y eps tienen forma (M, N) o (N,). `atip` = (ua, us), dos
    arreglos de uniformes de la misma forma, necesarios solo si
    prob_atipico > 0: hay atipico cuando ua < p, con signo + si us < 0,5."""
    V = np.atleast_2d(V)
    D = np.atleast_2d(descargando)
    eps = np.atleast_2d(eps)
    M, N = V.shape

    if ps.rho == 0.0:
        n = eps
    else:
        n = np.empty_like(eps)
        c = np.sqrt(1.0 - ps.rho**2)
        n[:, 0] = eps[:, 0]                  # arranque estacionario: varianza 1
        for k in range(1, N):
            n[:, k] = ps.rho * n[:, k - 1] + c * eps[:, k]

    sigma = np.where(D, ps.sigma_v * ps.factor_descarga, ps.sigma_v)
    sesgo = ps.deriva_total * (np.arange(N) / N)[None, :]
    g = volumen_aparente(V, ps)
    y = g + sesgo + sigma * n
    if ps.prob_atipico > 0.0:
        if atip is None:
            raise ValueError("Los atipicos requieren los sorteos `atip`.")
        ua, us = (np.atleast_2d(a) for a in atip)
        signo = np.where(us < 0.5, 1.0, -1.0)
        y = np.where(ua < ps.prob_atipico, g + signo * ps.magnitud_atipico * ps.sigma_v, y)
    return y


def medir(V: np.ndarray, descargando: np.ndarray, ps: ParametrosSensor,
          rng: np.random.Generator, dt: float = 1.0) -> np.ndarray:
    """Conveniencia: genera las normales y aplica la transformacion."""
    eps = rng.standard_normal(np.atleast_2d(V).shape)
    return medir_desde_eps(V, descargando, eps, ps, dt)
