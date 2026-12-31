"""Geometría estacionaria y axial de Kerr en unidades G = c = 1."""

import sympy as sp
from Tensores.metrica import Metrica
from Tensores.tensor import Tensor

class Kerr(Metrica):
    """Métrica de Kerr en coordenadas de Boyer–Lindquist (t, r, theta, phi).

    La signatura es (-, +, +, +). El término cruzado del elemento de línea
    lleva un factor dos porque g[t, phi] y g[phi, t] son iguales.
    """

    def __init__(self, M, a):
        """Fija la masa M y el momento angular específico a = J/M."""
        super().__init__()
        t, r, theta, phi = sp.symbols("t r theta phi", real=True)
        self.coords = (t, r, theta, phi)
        self.params["M"] = M
        self.params["a"] = a

    def tensor_metrico(self):
        """Construye los componentes covariantes a partir de Sigma y Delta."""
        M = self.params["M"]
        a = self.params["a"]
        _, r, theta, _ = self.coords

        Sigma = r**2 + a**2*sp.cos(theta)**2
        Delta = r**2 - 2*M*r + a**2
        g_tt = -(1 - 2*M*r/Sigma)
        g_rr = Sigma/Delta
        g_thth = Sigma
        g_phph = ((r**2 + a**2 + 2*M*r*a**2*sp.sin(theta)**2/Sigma)* sp.sin(theta)**2)
        g_tph = -2*M*r*a*sp.sin(theta)**2/Sigma

        return Tensor.from_matrix(
            sp.Matrix([
                [g_tt,   0,      0,      g_tph],
                [0,      g_rr,   0,      0],
                [0,      0,      g_thth, 0],
                [g_tph,  0,      0,      g_phph]
            ])
        )
