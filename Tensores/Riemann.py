"""Curvatura de Riemann a partir de la conexión de Levi-Civita y sus derivadas."""

import sympy as sp
from Tensores.tensor import Tensor

class Riemann(Tensor):
    """Tensor mixto de componentes R^ρ_σμν, antisimétrico en los últimos dos índices."""

    def __init__(self, metrica):
        """Construye las componentes de curvatura en las coordenadas de la métrica."""
        super().__init__(rank=4, dim=len(metrica.coords))
        self.metrica = metrica
        self.compute()

    def _riemann(self, rho, sigma, mu, nu):
        """Calcula R^ρ_σμν con el término ∂_μ Γ^ρ_νσ positivo y el intercambio μ ↔ ν negativo."""
        value = sp.Integer(0)
        Gamma = self.metrica.christoffel()
        dGamma = self.metrica.derivadas_christoffel()

        value += dGamma[rho, nu, sigma, mu] 
        value -= dGamma[rho, mu, sigma, nu]

        for idx, gamma in Gamma.select({0: rho, 1:mu}):
            lam = idx[2]
            value += gamma * Gamma[lam,nu,sigma]


        for idx, gamma in Gamma.select({0: rho, 1: nu}):
            lam = idx[2]
            value -= gamma * Gamma[lam, mu, sigma]

        return value

    def compute(self):
        """Selecciona índices candidatos a partir de las derivadas y productos de la conexión.

        Solo se evalúa una ordenación de cada par (mu, nu). La antisimetría
        determina el valor de la componente con esos índices intercambiados.
        """
        candidates = set()

        Gamma = self.metrica.christoffel()
        dGamma = self.metrica.derivadas_christoffel()

        ## Derivadas de la conexión
        for (rho, sigma, mu, alpha), value in dGamma.items():
            candidates.add((rho, sigma, alpha, mu))
            candidates.add((rho, sigma, mu, alpha))

        ## Productos de símbolos de Christoffel
        for idx1, gamma1 in Gamma.items():         
            rho, mu, lam = idx1
            for idx2, gamma2 in Gamma.select({0: lam}):
                _, nu, sigma = idx2
                candidates.add((rho, sigma, mu, nu))
                candidates.add((rho, sigma, nu, mu))

        ## Componentes candidatas
        for rho, sigma, mu, nu in candidates:
            if mu > nu:
                continue

            R = self._riemann(rho, sigma, mu, nu)

            if R != 0:
                self[rho,sigma,mu,nu] = R
                if mu != nu:
                    self[rho,sigma,nu,mu] = -R
