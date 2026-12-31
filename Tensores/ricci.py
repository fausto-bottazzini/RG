"""Contracción de la curvatura de Riemann para obtener el tensor de Ricci."""

from Tensores.tensor import Tensor

class Ricci(Tensor):
    """Tensor covariante de componentes R_σν = R^ρ_σρν."""

    def __init__(self, metrica):
        """Calcula el tensor de rango dos para la geometría indicada."""
        super().__init__(rank=2, dim=len(metrica.coords))
        self.metrica = metrica
        self.compute()

    def compute(self):
        """Suma las componentes de Riemann con el primer y el tercer índice iguales."""
        Riemann = self.metrica.riemann()

        for sigma in range(self.dim):
            for nu in range(self.dim):
                value = 0
                for idx, component in Riemann.select({1: sigma, 3: nu}):
                    rho = idx[0]
                    mu = idx[2]

                    if rho == mu:
                        value += component

                if value != 0:
                    self[sigma, nu] = value
