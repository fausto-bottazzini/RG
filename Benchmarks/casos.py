"""Mismas condiciones iniciales para la regresión y la medición del trazador general."""

import numpy as np

from Metricas.kerr import Kerr
from Plots.RayTracing import lensing
from Solver.ray_tracing import DiskEvent, EscapeEvent, HorizonEvent, SolverRayTracing


R0, R_MAX, FOV = 35., 100., 57.
RTOL, ATOL = 1e-9, 1e-11
SENSOR = (16, 12)
CASOS = ("minkowski", "schwarzschild", "rn", "hayward_regular", "kerr0", "kerr", "kerr_disco")


def preparar(nombre, sensor=SENSOR):
    """Construye el integrador, la cámara, los estados iniciales y los eventos de un caso.

    sensor se expresa como (ancho, alto). Los casos de Kerr usan M = 1 y el disco
    ecuatorial ocupa el intervalo radial de 4 a 16.
    """
    if nombre not in CASOS:
        raise ValueError(nombre)
    if nombre.startswith("kerr"):
        a = 0. if nombre == "kerr0" else 0.6
        metrica = Kerr(M=1., a=a)
        corte = 1 + np.sqrt(1 - a*a) + 1e-3
    else:
        metrica = lensing.METRICAS[nombre]
        corte = lensing.corte_interior(metrica, r0=R0, r_max=R_MAX)
    eventos = [EscapeEvent(R_MAX)]
    if corte is not None:
        eventos.insert(0, HorizonEvent(corte))
    if nombre == "kerr_disco":
        eventos.append(DiskEvent(4., 16.))
    x0, tetrada = lensing.construir_observador(metrica, R0)
    camara = lensing.construir_camara(x0, sensor, FOV)
    y0 = lensing.construir_rayos(camara, tetrada)
    solver = SolverRayTracing(metrica, rtol=RTOL, atol=ATOL)
    return solver, camara, y0, tuple(eventos)
