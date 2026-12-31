"""Geometría de vacío exterior a una fuente esférica sin rotación."""

import sympy as sp
from Tensores.metrica import Metrica
from Tensores.tensor import Tensor

class Schwarzschild(Metrica):
    """Métrica de Schwarzschild en (t, r, theta, phi), con r como radio areal."""

    def __init__(self, M):
        """Fija la masa M en unidades G = c = 1."""
        super().__init__()
        t, r, theta, phi = sp.symbols('t r theta phi', real = True)
        self.coords = (t, r, theta, phi)
        self.params["M"] = M 

    def tensor_metrico(self):
        """Construye la métrica diagonal en la carta singular en r = 2M."""
        M = self.params["M"]
        _, r, theta, _ = self.coords
        f = 1 - (2 * M) / r
        return Tensor.from_matrix(sp.diag(-f, 1/f, r**2, r**2*sp.sin(theta)**2))
