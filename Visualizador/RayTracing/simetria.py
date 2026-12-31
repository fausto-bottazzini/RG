"""Reducción del sensor por simetría esférica y reconstrucción de los rayos escapados."""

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
    """Agrupa los píxeles que tienen la misma pendiente respecto de la radial.

    Devuelve los ejes enteros, los índices del cuadrante y las pendientes.
    Como linspace incluye ambos extremos, la razón entre los pasos horizontal
    y vertical es (w/h)(h-1)/(w-1) para un sensor de ancho w y alto h.
    """
    w, h = camara.width, camara.height
    if min(w, h) < 2 or not 0 < camara.fov < np.pi:
        raise ValueError("Se requiere un sensor de al menos 2x2 y 0 < fov < pi.")
    if not np.array_equal(camara.foward, [-1., 0., 0.]):
        raise ValueError("La cámara debe apuntar radialmente hacia el centro.")

    ax, ay = w*(h-1), h*(w-1)
    divisor = int(np.gcd(ax, ay))
    ax, ay = ax//divisor, ay//divisor

    x = (2*np.arange(w, dtype=np.int64) - (w-1))*ax
    y = (2*np.arange(h, dtype=np.int64) - (h-1))*ay

    xx, yy = x[None, w//2:], y[h//2:, None]  # El cuadrante incluye los ejes de los sensores impares.
    if ((w-1)*ax)**2 + ((h-1)*ay)**2 > np.iinfo(np.int64).max:  # Si r² desborda, se usan solo las reflexiones.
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
    """Rota cada órbita hacia su plano y ordena los escapes por filas de la imagen."""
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
            radio = np.sqrt(float(x[j])**2 + float(y[i])**2)  # La base espacial ecuatorial es (X, -Z, Y).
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
    """Traza una órbita por pendiente y reconstruye la imagen para un observador estático.

    La cámara debe apuntar al centro y la tétrada debe coincidir con la base
    estática ecuatorial. El resultado conserva el estado de todos los píxeles.
    """

    _, r0, theta, phi = camara.posicion
    A, B = coeficientes_estaticos(metrica, r0)

    base = np.diag([1 / np.sqrt(A), 1 / np.sqrt(B), 1 / r0, 1 / r0])

    if (theta != np.pi / 2 or phi != 0. or not np.allclose(tetrada, base, atol=1e-14, rtol=1e-12)):
        raise ValueError("Se requiere el observador estático de referencia.")

    x, y, ids, p = reducir_sensor(camara)

    res = resolver_orbitas(metrica, r0, p, eventos=eventos, **opciones)

    return MapaRayos(*reconstruir(x, y, ids, camara.right, camara.up, *res), len(p))
