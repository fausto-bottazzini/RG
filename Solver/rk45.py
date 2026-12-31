"""Etapas de Dormand–Prince 5(4) compiladas con Numba a partir de los coeficientes de SciPy."""

from functools import lru_cache

import numpy as np
import sympy as sp
from numba import njit
from scipy.integrate import RK45

_ETAPAS = len(RK45.B) + 1

_A = np.zeros((_ETAPAS, _ETAPAS))
_A[:-1, :-2] = RK45.A
_A[-1, :-1] = RK45.B

_B4 = _A[-1] + RK45.E

@lru_cache(maxsize=16)
def compilar_rk45(variables, aceleraciones):
    """Compila el paso RK45 y lo reutiliza mientras las ecuaciones sean las mismas."""

    dim = len(aceleraciones)

    expr = tuple(sp.Float(a) if a.is_Number else a for a in aceleraciones)  # Numba requiere tipos uniformes.
    aceleracion = njit(error_model="numpy")(sp.lambdify([variables], expr, "math", cse=True))

    @njit(error_model="numpy")
    def derivada(y, out):
        """Escribe en out las velocidades y aceleraciones correspondientes al estado y."""
        a = aceleracion(y)

        for j in range(dim):
            out[j] = y[dim + j]
            out[dim + j] = a[j]

    @njit(error_model="numpy")
    def paso(y, h, atol, rtol, k1, k7, y5, error):
        """Avanza cada rayo con su paso y estima el error normalizado entre órdenes cinco y cuatro.

        Guarda los estados de quinto orden en y5 y las derivadas de los extremos
        en k1 y k7 para que el integrador pueda interpolar los eventos.
        """
        n = 2 * dim

        k = np.empty((_ETAPAS, n))  # Las etapas se reutilizan entre rayos.
        etapa = np.empty(n)

        for i in range(len(y)):
            derivada(y[i], k[0])

            for p in range(1, _ETAPAS):
                for j in range(n):
                    suma = _A[p, 0] * k[0, j]

                    for m in range(1, p):
                        suma += _A[p, m] * k[m, j]

                    etapa[j] = y[i, j] + h[i] * suma

                derivada(etapa, k[p])

            mayor = 0.

            for j in range(n):
                k1[i, j] = k[0, j]
                k7[i, j] = k[-1, j]
                y5[i, j] = etapa[j]

                suma = _B4[0] * k[0, j]

                for m in range(1, _ETAPAS):
                    suma += _B4[m] * k[m, j]

                y4 = y[i, j] + h[i] * suma

                escala = atol + rtol * max(abs(y[i, j]), abs(etapa[j]))
                mayor = np.maximum(mayor, abs(y4 - etapa[j]) / escala)

            error[i] = mayor
            
    return paso
