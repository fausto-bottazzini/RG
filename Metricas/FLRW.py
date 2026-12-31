"""Cosmologías homogéneas e isótropas en tiempo cósmico y coordenadas comóviles."""

import sympy as sp

from Tensores.metrica import Metrica
from Tensores.tensor import Tensor


class FLRW(Metrica):
    """Métrica de Friedmann–Lemaître–Robertson–Walker.

    El signo de k distingue las secciones espaciales cerradas, planas y abiertas.
    El factor a(t) determina cómo evolucionan sus distancias propias.
    """

    def __init__(self, k=0, a=None):
        """Define k y acepta a como constante, expresión o función de t.

        Con a=None se conserva una función simbólica para calcular derivadas.
        """
        super().__init__()
        self.coords = sp.symbols("t r theta phi", real=True)
        t = self.coords[0]

        if a is None:
            a = sp.Function("a")(t)
        elif callable(a):
            a = a(t)

        a = sp.sympify(a)

        if a.free_symbols - {t}:
            raise ValueError("El factor de escala debe depender únicamente de t.")

        self.params["k"] = k
        self.params["a"] = a

    def tensor_metrico(self):
        """Construye g en (t, r, theta, phi) con el factor a(t)² en el bloque espacial."""
        k = self.params["k"]
        a = self.params["a"]

        _, r, theta, _ = self.coords

        return Tensor.from_matrix(
            sp.diag(-1, a**2 / (1 - k*r**2), a**2 * r**2, a**2 * r**2 * sp.sin(theta)**2))
