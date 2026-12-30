import numpy as np

class Background:
    """Interfaz para un fondo muestreable por posición/dirección."""

    def sample(self, position, direction):
        """
        Parameters
        ----------
        position : ndarray, shape (N, 3)
            Punto de intersección del rayo con la superficie/fondo.

        direction : ndarray, shape (N, 3)
            Dirección de propagación del rayo.

        Returns
        -------
        colors : ndarray, shape (N, 3)
            RGB en [0, 1].
        """
        raise NotImplementedError


class GridBackground(Background):
    """
    Fondo plano cuadriculado.

    El fondo se considera el plano x = -distance.
    Las coordenadas (y, z) sobre ese plano generan la cuadrícula.
    """

    def __init__(self, *, distance=100.0,
                extent=60.0, spacing=10.0,
                linewidth=1.0, line_value=0.9,
                background_value=0.04,
                subgrid=True, subspacing=None, subline_value=0.25,
                tolerance=0.035):

        self.distance = float(distance)
        self.extent = float(extent)
        self.spacing = float(spacing)
        self.linewidth = float(linewidth)
        self.line_value = float(line_value)
        self.background_value = float(background_value)

        self.subgrid = bool(subgrid)

        if subspacing is None:
            subspacing = self.spacing / 5.0

        self.subspacing = float(subspacing)
        self.subline_value = float(subline_value)

        self.tolerance = float(tolerance)

        if self.distance <= 0:
            raise ValueError("distance debe ser positivo.")

        if self.extent <= 0:
            raise ValueError("extent debe ser positivo.")

        if self.spacing <= 0:
            raise ValueError("spacing debe ser positivo.")

        if self.subspacing <= 0:
            raise ValueError("subspacing debe ser positivo.")

        if self.linewidth <= 0 or self.tolerance <= 0:
            raise ValueError("linewidth y tolerance deben ser positivos.")

    def _lineas(self, eje, paso):
        distancia = np.abs(np.remainder(eje, paso) - 0.5 * paso)
        return distancia <= self.tolerance * self.linewidth * paso

    def _patron(self, y, z, *, panorama=False):
        """Los dos fondos comparten grosores, niveles de gris y subdivisiones."""
        niveles = np.array([self.background_value, self.subline_value, self.line_value])
        if panorama:
            niveles = np.rint(np.clip(niveles, 0., 1.) * 255).astype(np.uint8)
        valores = np.full(np.broadcast_shapes(y.shape, z.shape), niveles[0])
        if self.subgrid:
            secundaria = self._lineas(y, self.subspacing) | self._lineas(z, self.subspacing)
            valores[secundaria] = niveles[1]
        principal = self._lineas(y, self.spacing) | self._lineas(z, self.spacing)
        valores[principal] = niveles[2]
        return valores

    def sample(self, position, direction):
        position = np.asarray(position, dtype=float)
        if position.ndim != 2 or position.shape[1] != 3:
            raise ValueError("position debe tener forma (N, 3).")

        y, z = position[:, 1], position[:, 2]
        valores = self._patron(y, z)
        valores[(np.abs(y) > self.extent) | (np.abs(z) > self.extent)] = self.background_value
        return np.repeat(valores[:, None], 3, axis=1)

    def panorama(self, ancho=5400):
        """Grilla de 360° × 180°. La separación se expresa en grados."""
        alto = ancho // 2
        lon = (np.arange(ancho) + 0.5) * (360 / ancho) - 180
        lat = (np.arange(alto) + 0.5) * (180 / alto) - 90
        gris = self._patron(lon[None, :], lat[:, None], panorama=True)
        return np.repeat(gris[:, :, None], 3, axis=2)


def grilla_esferica():
    return GridBackground(spacing=5.).panorama()
