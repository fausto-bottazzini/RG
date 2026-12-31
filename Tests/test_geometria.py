"""Identidades tensoriales en puntos regulares de soluciones de vacío."""

import numpy as np
import pytest

from Metricas.kerr import Kerr
from Metricas.minkowski import Minkowski
from Metricas.schwarzschild import Schwarzschild


def denso(metrica, nombre, punto, rango):
    """Reconstruye un arreglo denso para contrastar las identidades componente a componente."""
    tensor = metrica.numeric(nombre)
    salida = np.zeros((metrica.g.dim,) * rango)
    for indice, valor in zip(tensor.indices, tensor.evaluar_valores(*punto), strict=True):
        salida[indice] = valor
    return salida


@pytest.mark.parametrize("metrica", [Minkowski(), Schwarzschild(M=1.), Kerr(M=1., a=.5)], ids=["minkowski", "schwarzschild", "kerr"])
def test_geometria_vacio(metrica):
    """Verifica la inversa, las simetrías de la conexión y de Riemann, Bianchi y el vacío."""
    punto = (.3, 10., 1.1, .7)
    g = denso(metrica, "metric", punto, 2)
    inversa = denso(metrica, "inverse_metric", punto, 2)
    gamma = denso(metrica, "christoffel", punto, 3)
    np.testing.assert_allclose(g @ inversa, np.eye(4), atol=1e-10, rtol=0)
    np.testing.assert_allclose(gamma, gamma.swapaxes(1, 2), atol=1e-10, rtol=0)

    R = np.einsum("ai,ibcd->abcd", g, denso(metrica, "riemann", punto, 4))  # Permite comprobar ambas antisimetrías.
    np.testing.assert_allclose(R, -R.swapaxes(0, 1), atol=1e-10, rtol=0)
    np.testing.assert_allclose(R, -R.swapaxes(2, 3), atol=1e-10, rtol=0)
    bianchi = R + R.transpose(0, 2, 3, 1) + R.transpose(0, 3, 1, 2)
    np.testing.assert_allclose(bianchi, 0., atol=1e-10)
    if isinstance(metrica, Minkowski):
        np.testing.assert_allclose(R, 0., atol=1e-10)
    else:
        assert np.max(np.abs(R)) > 1e-10

    np.testing.assert_allclose(denso(metrica, "ricci", punto, 2), 0., atol=1e-10)
    escalar = metrica.escalar_curvatura().subs(dict(zip(metrica.coords, punto)))
    assert abs(float(escalar)) < 1e-10
