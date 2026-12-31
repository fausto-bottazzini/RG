"""Regresión del trazador general y comparación con las rutas optimizadas."""

import json
from pathlib import Path

import numpy as np
import pytest

from Benchmarks.casos import CASOS, FOV, R0, R_MAX, SENSOR, preparar
from Metricas.kerr import Kerr
from Plots.RayTracing import _kerr, lensing
from Solver.invariantes import Invariantes
from Solver.kerr import mapa_cielo, mapa_disco
from Solver.ray_tracing import (DiskEvent, EscapeEvent, STATUS_DISK, STATUS_ESCAPE, STATUS_HORIZON)
from Visualizador.RayTracing.render import RayTracingRenderer


REFERENCIA = Path(__file__).resolve().parents[1] / "Benchmarks" / "referencia.json"


@pytest.fixture(scope="module")
def referencia():
    """Carga la referencia numérica compartida y comprueba que cubra todos los casos."""
    datos = json.loads(REFERENCIA.read_text(encoding="utf8"))
    assert set(datos) == set(CASOS)
    return datos


def errores_fisicos(metrica, inicial, final):
    """Calcula la mayor deriva por invariante, con escala unitaria para valores cercanos a cero."""
    inv = Invariantes(metrica)
    errores = {}
    for antes, despues in zip(inicial, final):
        a, b = inv.evaluar(antes), inv.evaluar(despues)
        for clave in a:
            if clave == "carter" and not isinstance(metrica, Kerr):
                continue
            error = abs(b[clave] - a[clave]) / max(1., abs(a[clave]))
            if not np.isfinite(error):
                raise AssertionError(f"Invariante no finita: {clave}")
            errores[clave] = max(errores.get(clave, 0.), float(error))
    return errores


@pytest.mark.parametrize("nombre", CASOS)
def test_trazador_general(nombre, referencia):
    """Compara eventos, direcciones e impactos con la referencia y controla la deriva física."""
    solver, camara, y0, eventos = preparar(nombre)
    resultado = solver.resolver(y0, eventos=eventos, progress=False)
    estado, status = resultado.estado, resultado.status
    assert np.isfinite(estado).all() and np.isfinite(resultado.parametro).all()
    escape = status == STATUS_ESCAPE
    captura = status == STATUS_HORIZON
    disco = status == STATUS_DISK
    assert np.all(escape | captura | disco) and escape.any()
    assert disco.any() == (nombre == "kerr_disco")
    assert captura.any() == (nombre not in ("minkowski", "hayward_regular"))
    esperado = referencia[nombre]
    np.testing.assert_array_equal(status, list(map(int, esperado["eventos"])))
    np.testing.assert_allclose(estado[escape, 1], R_MAX, rtol=0, atol=1e-8)
    if captura.any():
        np.testing.assert_allclose(estado[captura, 1], eventos[0].r_stop, rtol=0, atol=1e-10)
    if disco.any():
        np.testing.assert_allclose(estado[disco, 2], np.pi/2, rtol=0, atol=1e-10)
        if not np.all((estado[disco, 1] >= 4.) & (estado[disco, 1] <= 16.)):
            raise AssertionError("Impacto fuera del disco")

    _, direcciones = RayTracingRenderer._spherical_to_cartesian(estado[escape], posiciones=False)
    d = camara.rays()
    if nombre == "minkowski":
        np.testing.assert_allclose(direcciones, d[:, [0, 2, 1]] * [1, 1, -1], atol=2e-7, rtol=0.)
    if nombre in ("schwarzschild", "kerr0"):
        b = R0 * np.hypot(d[:, 1], d[:, 2]) / np.sqrt(1 - 2/R0)
        np.testing.assert_array_equal(captura, b < 3*np.sqrt(3))
    np.testing.assert_allclose(direcciones, esperado["direcciones"], atol=1e-6, rtol=0)
    if disco.any():
        np.testing.assert_allclose(estado[disco][:, [1, 3]], esperado["impactos"], atol=1e-6, rtol=0)

    limites = {  # La norma pierde precisión cerca del horizonte.
        "escape": dict(norma=1e-7, energia=5e-8, momento_angular=5e-6, carter=1e-5),
        "captura": dict(norma=3e-3, energia=1e-6, momento_angular=1e-6, carter=1e-4),
        "disco": dict(norma=2e-7, energia=5e-8, momento_angular=1e-6, carter=1e-6),
    }
    for tipo, mascara in (("escape", escape), ("captura", captura), ("disco", disco)):
        if mascara.any():
            errores = errores_fisicos(solver.evaluator.metrica, y0[mascara], estado[mascara])
            for clave, error in errores.items():
                assert error <= limites[tipo][clave], (tipo, clave, error)


def test_centro_regular():
    """Comprueba que el rayo central de Hayward regular salga por el punto antipodal."""
    metrica = lensing.METRICAS["hayward_regular"]
    x0, tetrada = lensing.construir_observador(metrica, R0)
    camara = lensing.construir_camara(x0, (3, 3), FOV)
    res = lensing.trazar_completo(metrica, camara, tetrada, (EscapeEvent(R_MAX),))
    np.testing.assert_array_equal(res.status, STATUS_ESCAPE)
    pos, direc = RayTracingRenderer.escapes(res)
    np.testing.assert_allclose(pos[4], [-R_MAX, 0., 0.], atol=1e-8, rtol=0.)
    np.testing.assert_allclose(direc[4], [-1., 0., 0.], atol=1e-10, rtol=0.)


def test_lotes_parciales():
    """Verifica que un último lote incompleto conserve el estado y el orden de los rayos."""
    solver, _, y0, eventos = preparar("schwarzschild")
    completo = solver.resolver(y0, eventos=eventos, progress=False)
    solver.batch_max = 37  # 192 rayos no se reparten en lotes completos de 37.
    por_lotes = solver.resolver(y0, eventos=eventos, progress=False)
    np.testing.assert_array_equal(por_lotes.status, completo.status)
    np.testing.assert_allclose(por_lotes.estado, completo.estado, rtol=1e-8, atol=1e-8)


def test_simetria_schwarzschild():
    """Compara capturas y condiciones de escape de la reducción orbital con el cálculo general."""
    metrica = lensing.METRICAS["schwarzschild"]
    solver, camara, y0, eventos = preparar("schwarzschild")
    _, tetrada = lensing.construir_observador(metrica, R0)
    general = solver.resolver(y0, eventos=eventos, progress=False)
    orbital = lensing.trazar_orbital(metrica, camara, tetrada, eventos=eventos, posiciones=True)
    np.testing.assert_array_equal(orbital.status, general.status)
    posicion, direccion = RayTracingRenderer.escapes(general)
    np.testing.assert_allclose(orbital.direccion, direccion, atol=1e-5, rtol=0)
    np.testing.assert_allclose(orbital.posicion, posicion, atol=1e-3, rtol=0)


def test_kerr_sin_giro():
    """Exige que Kerr con a = 0 reproduzca la sombra y las direcciones de Schwarzschild."""
    solver, _, y0, eventos = preparar("schwarzschild")
    general = solver.resolver(y0, eventos=eventos, progress=False)
    _, direccion = RayTracingRenderer.escapes(general)
    solver, _, y0, eventos = preparar("kerr0")
    kerr = solver.resolver(y0, eventos=eventos, progress=False)
    np.testing.assert_array_equal(kerr.status, general.status)
    np.testing.assert_allclose(RayTracingRenderer.escapes(kerr)[1], direccion, atol=1e-6, rtol=0)


def test_grillas_minkowski():
    """Comprueba la escala de grises y el rayo central en los dos fondos de espacio plano."""
    for fondo in ("grilla", "grilla_esferica"):  # La radial atraviesa el origen y llega al plano.
        imagen, rayos = lensing.main(metrica="minkowski", fondo=fondo, resolucion=(41, 31), ss=1, show=False, animar=False)
        np.testing.assert_array_equal(rayos.status, STATUS_ESCAPE)
        np.testing.assert_array_equal(imagen[..., 0], imagen[..., 1])
        np.testing.assert_array_equal(imagen[..., 0], imagen[..., 2])
        assert imagen[15, 20, 0] > 0
        assert (rayos.posicion is None) == (fondo == "grilla_esferica")


@pytest.mark.parametrize("inclinacion", [77., 90.])
@pytest.mark.parametrize("disco", [False, True], ids=["cielo", "disco"])
def test_kerr_especializado(inclinacion, disco):
    """Contrasta los mapas de Kerr con la integración de la misma cámara en cuatro dimensiones.

    Para el disco sin espesor se comprueban también el primer cruce ecuatorial,
    el tiempo coordenado, el azimut módulo 2π y la razón de frecuencias.
    """
    params = dict(a=.6, inclinacion=inclinacion, resolucion=SENSOR, radio=R0, fov=FOV, r_max=R_MAX)
    eventos = (DiskEvent(4., 16.),) if disco else ()
    general = _kerr.trazar(**params, eventos=eventos, progreso=False)
    escape, direcciones = _kerr.direcciones(general)
    captura = general.status == STATUS_HORIZON
    assert escape.any() and captura.any()
    if disco:
        mapa = mapa_disco(**params, r_in=4., r_out=16., espesor=0.).reshape(-1, 4)
        impacto = general.status == STATUS_DISK
        assert impacto.any()
        np.testing.assert_array_equal(mapa[:, 3] > 0, impacto)
        puntos = general.estado[impacto]  # El azimut se compara módulo 2π.
        np.testing.assert_allclose(mapa[impacto, :2], puntos[:, :2], atol=2e-6, rtol=0)
        delta = mapa[impacto, 2] - puntos[:, 3]
        np.testing.assert_allclose(np.angle(np.exp(1j*delta)), 0., atol=1e-6)

        inv = Invariantes(Kerr(M=1., a=params["a"]))  # La cámara mide frecuencia unitaria.
        for punto, g in zip(puntos, mapa[impacto, 3], strict=True):
            omega = 1 / (punto[1]**1.5 + params["a"])
            u = np.array([1., 0., 0., omega])
            u /= np.sqrt(-inv.norma(np.r_[punto[:4], u]))
            assert g == pytest.approx(1 / inv.killing(punto, u), abs=1e-6)
    else:
        mapa = mapa_cielo(**params).reshape(-1, 3)

    np.testing.assert_array_equal(np.all(mapa == 0., axis=1), captura)
    np.testing.assert_allclose(mapa[escape, :3], direcciones, atol=1e-6, rtol=0)
