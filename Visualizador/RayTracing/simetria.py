from typing import NamedTuple

import numpy as np
from numba import njit

from Solver.ray_tracing import STATUS_ESCAPE
from Solver.orbital import coeficientes_estaticos, resolver_orbitas


class MapaRayos(NamedTuple):
    """Un estado por píxel. Posición y dirección solo para escapes, en orden de píxel."""
    status: np.ndarray
    posicion: np.ndarray | None
    direccion: np.ndarray
    rayos_unicos: int


def reducir_sensor(camara):
    """Radios exactos de la grilla de Camara.rays_directions, sin formar N rayos."""
    w, h = camara.width, camara.height
    if min(w, h) < 2 or not 0 < camara.fov < np.pi:
        raise ValueError("Se requiere un sensor de al menos 2x2 y 0 < fov < pi.")
    if not np.array_equal(camara.foward, [-1., 0., 0.]):
        raise ValueError("La cámara debe apuntar radialmente hacia el centro.")

    # linspace incluye ambos extremos. En un rectángulo los pasos X e Y
    # difieren por el factor (w/h)*(h-1)/(w-1).
    ax, ay = w*(h-1), h*(w-1)
    divisor = int(np.gcd(ax, ay))
    ax, ay = ax//divisor, ay//divisor

    x = (2*np.arange(w, dtype=np.int64) - (w-1))*ax
    y = (2*np.arange(h, dtype=np.int64) - (h-1))*ay

    # Un cuadrante incluye todos los radios, incluso los ejes si w o h son impares.
    xx, yy = x[None, w//2:], y[h//2:, None]
    if ((w-1)*ax)**2 + ((h-1)*ay)**2 > np.iinfo(np.int64).max:
        # Para proporciones coprimas grandes quedan las reflexiones del cuadrante.
        ids = np.arange(xx.size * yy.size, dtype=np.int32).reshape(yy.size, xx.size)
        pendiente = np.hypot(xx, yy) * (np.tan(camara.fov/2) / (ay*(h-1)))
        return x, y, ids, pendiente.ravel()
    r2 = yy**2 + xx**2
    radios2, ids = np.unique(r2.ravel(), return_inverse=True)
    ids = ids.reshape(r2.shape).astype(np.int32)
    pendiente = np.sqrt(radios2) * (np.tan(camara.fov/2) / (ay*(h-1)))
    return x, y, ids, pendiente


@njit
def reconstruir(x, y, ids, right, up, estados, puntos, vectores):
    """Expande los resultados ecuatoriales en orden de píxel. Solo guarda escapes."""
    w, h = len(x), len(y)
    status = np.empty(w*h, dtype=np.int8)
    n = 0
    for i in range(h):
        for j in range(w):
            k = ids[abs(2*i-h+1)//2, abs(2*j-w+1)//2]
            status[i*w+j] = estados[k]
            if estados[k] == STATUS_ESCAPE:
                n += 1

    pos = np.empty((n, 3)) if puntos is not None else None
    direc = np.empty((n, 3))
    n = 0
    for i in range(h):
        for j in range(w):
            if status[i*w+j] != STATUS_ESCAPE:
                continue
            k = ids[abs(2*i-h+1)//2, abs(2*j-w+1)//2]
            radio = np.sqrt(float(x[j])**2 + float(y[i])**2)
            # En theta=pi/2 y phi=0 las bases espaciales son (X, -Z, Y).
            ty = (x[j]*right[2] + y[i]*up[2])/radio if radio else 0.
            tz = -(x[j]*right[1] + y[i]*up[1])/radio if radio else 0.
            if puntos is not None:
                pos[n, 0] = puntos[k, 0]
                pos[n, 1] = puntos[k, 1]*ty
                pos[n, 2] = puntos[k, 1]*tz
            direc[n, 0] = vectores[k, 0]
            direc[n, 1] = vectores[k, 1]*ty
            direc[n, 2] = vectores[k, 1]*tz
            n += 1
    return status, pos, direc


def trazar_orbital(metrica, camara, tetrada, *, eventos, **opciones):
    """Expande las órbitas ecuatoriales en la pantalla."""

    _, r0, theta, phi = camara.posicion
    A, B = coeficientes_estaticos(metrica, r0)

    base = np.diag([1 / np.sqrt(A), 1 / np.sqrt(B), 1 / r0, 1 / r0])

    if (theta != np.pi / 2 or phi != 0. or not np.allclose(tetrada, base, atol=1e-14, rtol=1e-12)):
        raise ValueError("Se requiere el observador estático de referencia.")

    x, y, ids, p = reducir_sensor(camara)

    res = resolver_orbitas(metrica, r0, p, eventos=eventos, **opciones)

    return MapaRayos(*reconstruir(x, y, ids, camara.right, camara.up, *res), len(p))
