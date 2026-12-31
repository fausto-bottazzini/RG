"""Superficies y proyecciones numéricas, sin abrir ventanas."""

import numpy as np
import pytest

from Metricas.schwarzschild import Schwarzschild

RTOL = 1e-9
ATOL = 1e-11


def casos_embedding():
    """Define la métrica, el dominio, la potencia de muestreo y dos trayectorias por caso."""
    from Metricas.de_sitter import DeSitter
    from Metricas.FLRW import FLRW
    from Metricas.hayward import Hayward
    from Metricas.kerr import Kerr
    from Metricas.minkowski import Minkowski
    from Metricas.reissner_nordstrom import ReissnerNordstrom

    flrw = FLRW(k=1, a=lambda t: 1 + t / 10)

    def ecuatorial(r, vr, vphi, limite):
        """Prepara la posición ecuatorial, el vector inicial y el límite del parámetro afín."""
        return (0, r, np.pi/2, 0), (1, vr, 0, vphi), limite

    orbita = ecuatorial(12, -0.045, 0.026, 320)
    rayo = ecuatorial(13.5, -0.85, 0.0285, 65)
    paso = ecuatorial(12, -0.65, 0.026, 65)
    return {
        "schwarzschild": (Schwarzschild(1.), (2.001, 15), 4, orbita, rayo),
        "kerr": (Kerr(1., 0.9), (1 + np.sqrt(0.19) + 0.001, 15), 4, orbita, rayo),
        "rn": (ReissnerNordstrom(1., 0.8), (1.601, 15), 4, orbita, rayo),
        "hayward": (Hayward(1., 0.6), (1.77125, 15), 4, orbita, rayo),
        "hayward_regular": (Hayward(1., 1.), (0.001, 15), 1, orbita, rayo),
        "ds": (DeSitter(0.006), (0.001, 15), 1, paso, rayo),
        "flrw": (flrw, (0.001, 0.9), 1,
                 ecuatorial(0.7, -0.4, 0.45, 6), ecuatorial(0.7, -0.6, -0.4, 6)),
        "ads": (DeSitter(-0.006), None, 1, paso, rayo),
        "minkowski": (Minkowski(), None, 1,
                 ((0, -8, -5, 0), (1, 0.8, 0.4, 0), 20),
                 ((0, -8, 4, 0), (1, 1, -0.35, 0), 16)),
    }


CASOS = casos_embedding()

@pytest.mark.parametrize("caso", CASOS)
def test_proyeccion_y_norma(caso):
    """Comprueba las normas temporal y nula y la proyección donde se construye una superficie.

    En Schwarzschild se contrasta además el perfil con la solución analítica.
    """
    from Plots.Embedding._common import limite_radial
    from Solver.invariantes import Condiciones
    from Solver.solver import SolverGeodesica
    from Visualizador.embedding import Embedding
    from Visualizador.escena import EscenaEmbedding

    metrica, dominio, power, temporal, rayo = CASOS[caso]
    solver = SolverGeodesica(metrica)
    condiciones = Condiciones(metrica)
    escena = None
    eventos = None
    if dominio is not None:
        rmin, rmax = dominio
        eventos = (limite_radial(rmin, -1), limite_radial(rmax, +1))
        embedding = Embedding(metrica, fijas={0: 0., 2: np.pi/2})
        escena = EscenaEmbedding(embedding, rmin, rmax, nq=120, nphi=72, power=power)
        X, Y, Z = escena.build_surface()
        if X.shape != (120, 72) or not np.isfinite([X, Y, Z]).all():
            raise ValueError("Superficie inválida.")
        if isinstance(metrica, Schwarzschild):
            M = metrica.params["M"]
            ref = np.sqrt(8*M) * (np.sqrt(X[:, 0]-2*M) - np.sqrt(rmin-2*M))
            np.testing.assert_allclose(Z[:, 0], ref, atol=0.001 * ref[-1], rtol=0.)

    for tipo, inicial in (("timelike", temporal), ("null", rayo)):
        x0, u, limite = inicial
        u0 = condiciones.normalizar(x0, u, tipo=tipo, signo=+1)
        sol = solver.resolver(x0, u0, (0., limite), eventos=eventos, rtol=RTOL, atol=ATOL, max_step=limite/240)
        assert sol.success, sol.message
        assert np.isfinite(sol.y).all()
        normas = np.array([condiciones.normalizacion(y[:4], y[4:]) for y in sol.y.T])
        np.testing.assert_allclose(normas, condiciones.TIPOS[tipo], atol=1e-6, rtol=0)
        if escena is not None:
            np.testing.assert_allclose(sol.y[2], np.pi/2, atol=1e-9, rtol=0.)
            geo = escena.add_geodesica(sol, nombre=tipo)
            np.testing.assert_array_equal(geo.parametro, sol.t)
            rho, z = embedding.profile(np.clip(sol.y[1], rmin, rmax))
            np.testing.assert_allclose(np.hypot(geo.x, geo.y), rho, atol=1e-11)
            np.testing.assert_allclose(geo.z, z, atol=1e-11)
