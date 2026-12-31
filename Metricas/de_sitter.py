"""Familia estática de espacios con constante cosmológica y masa nula."""

import sympy as sp
from Tensores.metrica import Metrica
from Tensores.tensor import Tensor

class DeSitter(Metrica):
    """Geometría en coordenadas esféricas (t, r, theta, phi).

    Lambda positiva da de Sitter, nula da Minkowski y negativa da anti-de Sitter.
    """

    def __init__(self, Lambda):
        """Fija la constante cosmológica Lambda, en unidades de longitud inversa al cuadrado."""
        super().__init__()
        t, r, theta, phi = sp.symbols("t r theta phi", real=True)
        self.coords = (t, r, theta, phi)
        self.params["Lambda"] = Lambda

    def tensor_metrico(self):
        """Construye la métrica diagonal con factor radial 1 - Lambda*r²/3."""
        Lambda = self.params["Lambda"]
        _, r, theta, _ = self.coords
        f = 1 - Lambda*r**2/3
        return Tensor.from_matrix(sp.diag(-f, 1/f, r**2, r**2*sp.sin(theta)**2))
