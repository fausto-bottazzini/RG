"""Cámara estática y proyección de fondos para las visualizaciones de Kerr."""

from pathlib import Path

import numpy as np

from Metricas.kerr import Kerr
from Solver.ray_tracing import (SolverRayTracing, HorizonEvent, EscapeEvent, STATUS_ESCAPE, STATUS_HORIZON)
from Tensores.operaciones import tetrada_obs, transformar_vector
from Visualizador.RayTracing.cam import Camara
from Visualizador.RayTracing.cielo import Cielo, rotulo
from Visualizador.RayTracing.render import RayTracingRenderer
from Visualizador.RayTracing.background import grilla_esferica


SALIDA = Path(__file__).resolve().parents[1] / "graficos"
FONDOS = Path(__file__).with_name("fondos")
TEXTURAS = {
    "cielo": FONDOS / "eso0932a.jpg",
    "gaia": FONDOS / "starmap_2020_4k.webp",
    "estrellas": FONDOS / "hiptyc_2020_4k.webp",
}


def sensor(metrica, resolucion, inclinacion, radio, fov):
    """Genera un estado inicial de ocho componentes por píxel en el orden de la imagen.

    La inclinación se mide en grados desde el eje de giro. Esta cámara usa una
    tétrada fuera de la ergosfera y excluye los polos de la carta esférica.
    """
    if not 0 < inclinacion < 180 or not 0 < fov < 180:
        raise ValueError("La inclinación y el FOV deben estar entre 0 y 180 grados.")
    x = np.array([0., radio, np.deg2rad(inclinacion), 0.])
    gtt = metrica.numeric("metric").evaluar_componente((0, 0), *x)
    if not gtt < 0:
        raise ValueError("La cámara estática debe quedar fuera de la ergosfera.")
    u = np.array([1/np.sqrt(-gtt), 0., 0., 0.])
    base = tetrada_obs(metrica, x, u)
    cam = Camara(resolucion, np.deg2rad(fov), x, foward=(-1, 0, 0), up=(0, -1, 0))
    local = cam.rays_local().reshape(*cam.shape, 4)[::-1].reshape(-1, 4)  # Arriba es -theta y derecha, +phi.
    y0 = np.empty((len(local), 8))
    y0[:, :4] = x
    y0[:, 4:] = transformar_vector(base, local)
    return y0


def trazar(a, inclinacion, resolucion, *, radio=35., fov=39., r_max=1000., eventos=(), progreso=True):
    """Traza la cámara de Kerr con el integrador general y verifica los estados finales.

    Los eventos adicionales compiten con los cortes de horizonte y escape.
    La resolución sigue el orden (ancho, alto).
    """
    if not -1 < a < 1:
        raise ValueError("Se requiere |a| < 1.")
    horizonte = 1 + np.sqrt(1-a*a)
    if not horizonte + 1e-3 < radio < r_max:
        raise ValueError("Revisá la posición de la cámara y el radio de escape.")
    if len(resolucion) != 2 or min(resolucion) < 2:
        raise ValueError("Se necesita un sensor de al menos 2 × 2.")

    metrica = Kerr(M=1., a=a)
    y0 = sensor(metrica, resolucion, inclinacion, radio, fov)
    cortes = (HorizonEvent(horizonte + 1e-3), EscapeEvent(r_max), *eventos)
    solver = SolverRayTracing(metrica, rtol=1e-9, atol=1e-11)
    res = solver.resolver(y0, eventos=cortes, progress=progreso)
    validos = (STATUS_ESCAPE, STATUS_HORIZON, *(ev.code for ev in eventos))
    fallos = ~np.isin(res.status, validos) | ~np.isfinite(res.estado).all(axis=1)
    if fallos.any():
        raise RuntimeError(f"Hay {fallos.sum()} rayos sin resolver.")
    return res


def direcciones(res):
    """Devuelve la máscara de escapes y sus direcciones en los ejes del cielo (vx, -vz, vy)."""
    escape = res.status == STATUS_ESCAPE
    _, v = RayTracingRenderer._spherical_to_cartesian(res.estado[escape], posiciones=False)
    return escape, v[:, [0, 2, 1]] * [1., -1., 1.]


def preparar_fondo(nombre, resolucion, escape, vectores):
    """Prepara la imagen de fondo y la función que añade el crédito al terminar la composición."""
    ancho, alto = resolucion
    rgb = np.zeros((alto, ancho, 3), dtype=np.uint8)
    if nombre is None:
        return rgb, rotulo(resolucion, None)
    if nombre == "grilla_esferica":
        cielo = Cielo(grilla_esferica(), giro=0.)
    else:
        cielo = Cielo(TEXTURAS[nombre], giro=24., fase=94. if nombre == "gaia" else 0.)
    if escape.any():
        estados = np.full(len(vectores), STATUS_ESCAPE, dtype=np.int8)
        uv = cielo.proyectar(estados, vectores, (1, len(vectores)))
        rgb.reshape(-1, 3)[escape] = cielo.cuadros(uv)(0)[0]
    return rgb, rotulo(resolucion, cielo.credito)
