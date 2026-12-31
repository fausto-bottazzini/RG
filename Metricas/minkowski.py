"""Espacio-tiempo plano en coordenadas cartesianas inerciales."""

import sympy as sp
from Tensores.metrica import Metrica
from Tensores.tensor import Tensor

class Minkowski(Metrica):
    """Métrica de Minkowski con signatura (-, +, +, +)."""

    def __init__(self):
        """Establece el orden de las coordenadas cartesianas (t, x, y, z)."""
        super().__init__()
        t, x, y, z = sp.symbols("t x y z", real=True)
        self.coords = (t, x, y, z)

    def tensor_metrico(self):
        """Devuelve el tensor diagonal constante de Minkowski."""
        return Tensor.from_matrix(
            sp.diag(-1, 1, 1, 1))
