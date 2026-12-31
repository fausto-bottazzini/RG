"""Integración de una trayectoria individual con los métodos de scipy.integrate.solve_ivp."""

import numpy as np
from scipy.integrate import solve_ivp
from Solver.geodesica import GeodesicaEvaluator

class SolverGeodesica:
    """Resuelve el sistema geodésico de primer orden en la métrica indicada."""

    def __init__(self, metrica):
        """Crea el evaluador numérico y obtiene la dimensión de la métrica."""
        self.evaluator = GeodesicaEvaluator(metrica)
        self.dim = self.evaluator.dim

    def _rhs(self, lam, y):
        """Adapta la derivada del estado concatenado a la interfaz de solve_ivp."""
        out = np.empty(2 * self.dim, dtype = float)
        self.evaluator.sistema(y, out)
        return out

    def resolver(self, x0, u0, intervalo, *, metodo="DOP853", rtol=1e-9, atol=1e-11, max_step=np.inf, eventos=None):
        """Integra una geodésica y devuelve el resultado de solve_ivp.

        Parámetros
        ----------
        x0, u0 : array_like
            Posición y vector tangente iniciales en el orden de la métrica.
        intervalo : tuple
            Valores inicial y final del parámetro afín.
        metodo : str
            Método de integración de SciPy. Por defecto se usa DOP853.
        rtol, atol : float
            Tolerancias relativa y absoluta del integrador.
        max_step : float
            Cota superior del paso en unidades del parámetro afín.
        eventos : función o secuencia de funciones, opcional
            Ceros que se registran o detienen la integración si son terminales.

        En el resultado, t contiene el parámetro afín y cada columna de y contiene
        la posición seguida del vector tangente en esa muestra.
        """

        x0 = np.asarray(x0, dtype=float)
        u0 = np.asarray(u0, dtype=float)

        if x0.shape != (self.dim,):
            raise ValueError(f"x0 debe tener forma ({self.dim},)")

        if u0.shape != (self.dim,):
            raise ValueError(f"u0 debe tener forma ({self.dim},)")

        y0 = np.empty(2 * self.dim, dtype=float)

        y0[:self.dim] = x0
        y0[self.dim:] = u0

        return solve_ivp(self._rhs, intervalo, y0, method=metodo, rtol=rtol, atol=atol, max_step=max_step, events=eventos)
