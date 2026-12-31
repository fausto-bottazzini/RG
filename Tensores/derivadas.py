"""Derivadas parciales simbólicas con la coordenada de derivación en el último índice."""

import sympy as sp
from Tensores.tensor import Tensor

class DerivadasMetrica(Tensor):
    """Tensor de componentes dg[i, j, k] = ∂_k g_ij."""

    def __init__(self, metrica):
        """Reserva tres índices y deriva las componentes de la métrica."""
        super().__init__(rank=3, dim=len(metrica.coords))
        self.metrica = metrica
        self.compute()

    def compute(self):
        """Deriva respecto de las coordenadas presentes y conserva la simetría de g."""
        coords = self.metrica.coords

        for (i,j), gij in self.metrica.g.items():

            variables = frozenset(gij.free_symbols)
            for k, coord in enumerate(coords):
                if coord not in variables:
                    continue

                dg = sp.diff(gij, coord)

                if dg == 0:
                    continue

                self[i,j,k] = dg
                if i != j:
                    self[j,i,k] = dg


class DerivadasChristoffel(Tensor):
    """Derivadas de la conexión en el orden dGamma[mu, nu, lam, alpha] = ∂_alpha Γ^μ_νλ."""

    def __init__(self, metrica):
        """Prepara las derivadas necesarias para construir la curvatura."""
        super().__init__(rank=4, dim=len(metrica.coords))
        self.metrica = metrica
        self.compute()

    def compute(self):
        """Deriva cada símbolo de Christoffel solo respecto de sus coordenadas explícitas."""
        coords = self.metrica.coords
        Gamma = self.metrica.christoffel()

        for (mu, nu, lam), gamma in Gamma.items():
            variables = frozenset(gamma.free_symbols)
            for alpha, coord in enumerate(coords):
                if coord not in variables:
                    continue

                dgamma = sp.diff(gamma, coord)

                if dgamma == 0:
                    continue

                self[mu, nu, lam, alpha] = dgamma
