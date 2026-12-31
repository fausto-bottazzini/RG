"""Curvatura escalar obtenida por contracción de Ricci con la métrica inversa."""

import sympy as sp

class EscalarCurvatura:
    """Representa la expresión simbólica R = g^μν R_μν."""

    def __init__(self, metrica):
        """Calcula y conserva el escalar de la métrica en value."""
        self.metrica = metrica
        self.value = self.compute()

    def __getstate__(self):
        """Omite la referencia a la métrica al serializar el resultado."""
        state = self.__dict__.copy()
        state.pop("metrica", None)
        return state

    def compute(self):
        """Suma las contribuciones de las componentes almacenadas de la inversa."""
        g_inv = self.metrica.g_inv
        Ricci = self.metrica.ricci()

        value = sp.Integer(0)

        for (mu,nu), gij in g_inv.items():

            value += gij * Ricci[mu,nu]

        return value
