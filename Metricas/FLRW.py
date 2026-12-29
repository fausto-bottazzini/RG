import sympy as sp

from Tensores.metrica import Metrica
from Tensores.tensor import Tensor


class FLRW(Metrica):
    """
    Métrica de Friedmann-Lemaître-Robertson-Walker.

    k = +1    geometría cerrada
    k =  0    geometría plana
    k = -1    geometría abierta

    a puede ser una constante, una función de t
    o None para mantener el factor de escala simbólico.
    """

    def __init__(self, k=0, a=None):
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
        k = self.params["k"]
        a = self.params["a"]

        _, r, theta, _ = self.coords

        return Tensor.from_matrix(
            sp.diag(-1, a**2 / (1 - k*r**2), a**2 * r**2, a**2 * r**2 * sp.sin(theta)**2))