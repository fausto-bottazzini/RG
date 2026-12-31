"""Proyección de los rayos de escape sobre un plano y composición de la imagen RGB."""

import numpy as np
from Solver.ray_tracing import (STATUS_ESCAPE, STATUS_HORIZON)

class RayTracingRenderer:
    """Combina un fondo plano con la máscara de captura del trazador."""

    def __init__(self, background, *, horizon_color=(0.0, 0.0, 0.0)):
        """Configura el fondo y el color RGB de las capturas."""
        self.background = background
        self.horizon_color = np.asarray(horizon_color, dtype=float)

        if self.horizon_color.shape != (3,):
            raise ValueError("horizon_color debe tener forma (3,).")

    @staticmethod
    def _spherical_to_cartesian(state, *, posiciones=True):
        """Convierte estados (t, r, theta, phi, ut, ur, utheta, uphi) en datos cartesianos.

        Devuelve posiciones y direcciones unitarias. Con posiciones=False se omite
        el cálculo de los puntos y se devuelve None en su lugar.
        """
        r = state[:, 1]
        theta = state[:, 2]
        phi = state[:, 3]

        ur = state[:, 5]
        utheta = state[:, 6]
        uphi = state[:, 7]

        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)

        sin_phi = np.sin(phi)
        cos_phi = np.cos(phi)

        position = None
        if posiciones:
            position = np.column_stack((r*sin_theta*cos_phi, r*sin_theta*sin_phi, r*cos_theta))

        vx = (ur * sin_theta * cos_phi + r * utheta * cos_theta * cos_phi - r * sin_theta * uphi * sin_phi)
        vy = (ur * sin_theta * sin_phi + r * utheta * cos_theta * sin_phi + r * sin_theta * uphi * cos_phi)
        vz = (ur * cos_theta - r * utheta * sin_theta)

        direction = np.column_stack((vx, vy, vz))
        norm = np.linalg.norm(direction, axis=1, keepdims=True)
        direction /= np.maximum(norm, np.finfo(float).eps)

        return position, direction

    @staticmethod
    def _intersect_plane_x(position, direction, x_plane):
        """Interseca las rectas p + s d con x = x_plane y marca los cruces hacia adelante."""
        dx = direction[:, 0]
        numerador = (x_plane - position[:, 0])
        valid_direction = (np.abs(dx) > np.finfo(float).eps)

        s = np.zeros(len(position), dtype=float)
        np.divide(numerador, dx, out=s, where=valid_direction)

        valid = valid_direction & (s >= -1e-12 * abs(x_plane))  # El rayo axial puede terminar justo en el plano.
        hit = (position + s[:, None] * direction)

        return hit, valid

    @classmethod
    def escapes(cls, resultado, *, posiciones=True):
        """Obtiene posiciones y direcciones de escape en orden de píxel para ambos trazadores."""
        if not np.isin(resultado.status, (STATUS_ESCAPE, STATUS_HORIZON)).all():
            raise ValueError("Hay rayos sin resolver o eventos incompatibles con el fondo.")
        if hasattr(resultado, "direccion"):
            if posiciones and resultado.posicion is None:
                raise ValueError("El plano requiere las posiciones de escape.")
            return resultado.posicion, resultado.direccion

        estados = resultado.estado[resultado.status == STATUS_ESCAPE]
        return cls._spherical_to_cartesian(estados, posiciones=posiciones)

    def render(self, resultado, camara, *, background_distance=None, ss=1):
        """Proyecta los escapes sobre el fondo, colorea las capturas y promedia ss² muestras.

        Devuelve una imagen RGB en [0, 1] con alto y ancho divididos por ss.
        """
        status = resultado.status
        if status.size != camara.width * camara.height:
            raise ValueError("La cantidad de rayos no coincide con la cámara.")
        if ss < 1 or camara.width % ss or camara.height % ss:
            raise ValueError("El sensor debe ser múltiplo del sobremuestreo.")

        distancia = self.background.distance if background_distance is None else background_distance
        posicion, direccion = self.escapes(resultado)
        w, h = camara.width // ss, camara.height // ss
        imagen = np.empty((h, w, 3))
        paso = max(1, 262144 // (camara.width * ss))  # Se procesan filas completas para limitar los temporales.
        inicio = 0
        for fila in range(0, h, paso):
            filas = min(paso, h - fila)
            bloque = status[fila*w*ss**2:(fila+filas)*w*ss**2]
            indices = np.flatnonzero(bloque == STATUS_ESCAPE)
            fin = inicio + indices.size
            d = direccion[inicio:fin]
            hit, valid = self._intersect_plane_x(posicion[inicio:fin], d, -distancia)
            rgb = np.zeros((bloque.size, 3))
            rgb[bloque == STATUS_HORIZON] = self.horizon_color
            rgb[indices[valid]] = self.background.sample(hit[valid], d[valid])
            imagen[fila:fila+filas] = rgb.reshape(filas, ss, w, ss, 3).mean(axis=(1, 3))
            inicio = fin
        return np.clip(imagen, 0., 1., out=imagen)
