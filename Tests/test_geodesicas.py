"""Controles analíticos y de integración en unidades M = 1."""

import numpy as np
import pytest

from Metricas.kerr import Kerr
from Metricas.schwarzschild import Schwarzschild
from Solver.invariantes import Invariantes
from Solver.solver import SolverGeodesica


X0 = np.array([0., 10., np.pi/2, 0.])
CASOS = [
    pytest.param(Schwarzschild(M=1.), 0., id="schwarzschild"),
    pytest.param(Kerr(M=1., a=.5), 0., id="kerr-ecuatorial"),
    pytest.param(Kerr(M=1., a=.5), .02, id="kerr-inclinada"),
]


def integrar(solver, x, u, duracion, *, rtol=1e-9, eventos=None):
    """Integra con DOP853 y exige una solución exitosa con estados finitos."""
    sol = solver.resolver(x, u, (0., duracion), metodo="DOP853", rtol=rtol, atol=rtol/100, eventos=eventos)
    assert sol.success, sol.message
    assert np.isfinite(sol.y).all()
    return sol


def test_caida_radial():
    """Comprueba que el radio disminuya hasta el corte sin desviación angular."""
    def corte(t, y):
        """Detecta el radio de detención antes de la singularidad de coordenadas."""
        return y[1] - 2.001  # El horizonte es singular en esta carta.

    corte.terminal = True
    corte.direction = -1
    solver = SolverGeodesica(Schwarzschild(M=1.))
    sol = integrar(solver, X0, [1., -.1, 0., 0.], 50., eventos=corte)
    assert sol.status == 1
    assert sol.y[1, -1] == pytest.approx(2.001, abs=1e-10)
    assert np.all(np.diff(sol.y[1]) < 0)
    np.testing.assert_allclose(sol.y[2], np.pi/2, atol=1e-12, rtol=0)
    np.testing.assert_allclose(sol.y[3], 0., atol=1e-12)


def test_orbita_circular():
    """Verifica una vuelta completa y los valores analíticos de energía y momento angular."""
    metrica = Schwarzschild(M=1.)
    r = X0[1]
    energia = (1 - 2/r) / np.sqrt(1 - 3/r)
    momento = np.sqrt(r) / np.sqrt(1 - 3/r)
    u = [energia/(1 - 2/r), 0., 0., momento/r**2]
    sol = integrar(SolverGeodesica(metrica), X0, u, 2*np.pi/u[3])
    datos = Invariantes(metrica).trayectoria(sol)
    np.testing.assert_allclose(sol.y[1], r, atol=1e-7, rtol=0)
    np.testing.assert_allclose(sol.y[2], np.pi/2, atol=1e-8, rtol=0)
    assert sol.y[3, -1] == pytest.approx(2*np.pi, abs=1e-7)
    for clave, valor in (("energia", energia), ("momento_angular", momento), ("norma", -1.)):
        np.testing.assert_allclose(datos[clave], valor, atol=1e-8, rtol=0)


@pytest.mark.parametrize("metrica,vel_theta", CASOS)
def test_invariantes(metrica, vel_theta):
    """Controla la deriva de las constantes de movimiento, incluida Q en Kerr."""
    sol = integrar(SolverGeodesica(metrica), X0, [1.2, -.05, vel_theta, .08], 100.)
    datos = Invariantes(metrica).trayectoria(sol)
    claves = ["norma", "energia", "momento_angular"]
    if isinstance(metrica, Kerr):
        claves.append("carter")
        assert datos["carter"][0] == pytest.approx((X0[1]**2 * vel_theta)**2, abs=1e-10)
    for clave in claves:
        valores = datos[clave]
        assert np.isfinite(valores).all()
        np.testing.assert_allclose(valores, valores[0], atol=1e-8, rtol=0, err_msg=clave)


@pytest.mark.parametrize("metrica,vel_theta", CASOS)
def test_reversibilidad(metrica, vel_theta):
    """Invierte la tangente final y comprueba el regreso al estado inicial con velocidad opuesta."""
    solver = SolverGeodesica(metrica)
    u = np.array([1.2, -.05, vel_theta, .08])
    ida = integrar(solver, X0, u, 50.).y[:, -1]
    vuelta = integrar(solver, ida[:4], -ida[4:], 50.).y[:, -1]
    np.testing.assert_allclose(vuelta, np.r_[X0, -u], atol=1e-7, rtol=0)


@pytest.mark.parametrize("metrica,vel_theta", CASOS)
def test_convergencia(metrica, vel_theta):
    """Compara el estado final con una integración de referencia al reducir las tolerancias."""
    solver = SolverGeodesica(metrica)
    u = [1.2, -.05, vel_theta, .08]
    ref = integrar(solver, X0, u, 100., rtol=1e-12).y[:, -1]
    errores = []
    for tol in (1e-6, 1e-8, 1e-9, 1e-10):
        final = integrar(solver, X0, u, 100., rtol=tol).y[:, -1]
        errores.append(np.max(np.abs(final - ref) / np.maximum(1., np.abs(ref))))
    assert errores[-1] < errores[0]
    assert errores[-1] < 1e-8
    assert np.all(np.array(errores[1:]) <= 1.5 * np.array(errores[:-1]))
