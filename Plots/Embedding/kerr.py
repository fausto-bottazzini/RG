"""Arrastre de sistemas de referencia sobre una sección ecuatorial de Kerr."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from Metricas.kerr import Kerr

from Plots.Embedding._common import (crear_escena, agregar_geodesicas, presentar)


## Arrastre de referencia

def dibujar_arrastre(escena, nr=10, nphi=20):
    """Dibuja la velocidad angular de los observadores de momento angular nulo (ZAMO)."""

    _, ax = escena.ensure_axes()
    
    r = np.linspace(escena.qmin + 0.15, escena.qmax, nr)

    escena.build_surface()

    rho, z = escena.embedding.profile(r)

    metrica = escena.embedding.metrica
    g = metrica.numeric("metric").evaluar(0.0, r, np.pi / 2, 0.0) 

    omega = -g.get((0, 3), 0.0) / g[3, 3]
    escala = np.max(np.abs(omega))

    if escala == 0:
        return

    longitud = 2.1 * np.cbrt(omega / escala)  # La raíz cúbica hace visibles las flechas exteriores.

    phi = np.linspace(0.0, 2 * np.pi, nphi, endpoint=False)
    c = np.cos(phi)
    s = np.sin(phi)

    ax.quiver(rho[:, None] * c, rho[:, None] * s, z[:, None], 
              -longitud[:, None] * s, longitud[:, None] * c, 0.0, 
              color="white", alpha=0.85, linewidth=1.0, arrow_length_ratio=0.28)


## Visualización

def main(save=False, ani=False, show=True):
    """Superpone una caída inicialmente retrógrada al campo de arrastre de Kerr."""
    a = 0.99
    rmin = 1 + np.sqrt(1 - a**2) + 0.001

    escena = crear_escena(Kerr(1.0, a), rmin, 20.0, nq=160, nphi=80, cmap="inferno_r")
    datos = [(20.0, 0.0, -0.01, "Caída retrógrada")]
    agregar_geodesicas(escena, datos, tipo="timelike", lambda_max=500, color="white", linewidth=1.4, particle_size=9)
    dibujar_arrastre(escena)

    return presentar(escena, "kerr_arrastre", ani=ani, save=save, show=show, frames=500, estela=80, alpha=0.45)

if __name__ == "__main__":
    main(ani=True)
