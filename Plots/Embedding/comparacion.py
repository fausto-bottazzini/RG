"""Comparación de secciones espaciales con la misma escala en todos los paneles."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from Metricas.FLRW import FLRW

from Metricas.schwarzschild import Schwarzschild
from Metricas.hayward import Hayward
from Metricas.reissner_nordstrom import ReissnerNordstrom
from Metricas.kerr import Kerr

from Plots.Embedding._common import (crear_escena, finalizar, MALLA_COMPARACION, FPS)


## Comparación de superficies

def comparar(casos, nombre, *, rmax=10.0, t0=0.0, evolucion=None, save=False, show=True):
    """Dibuja los casos en paralelo y, si hay evolución, escala cada malla con a(t)/a(t0)."""

    fig = plt.figure(figsize=(5 * len(casos), 5), facecolor="#0b101b")
    fig.subplots_adjust(left=0, right=1, top=0.90, bottom=0.07, wspace=0)

    def preparar(titulo, metrica, rmin, power, signo_z=1):
        """Construye una escena con el intervalo radial y la signatura del panel."""
        escena = crear_escena(metrica, rmin, rmax, power=power, signo_z=signo_z, t0=t0, nq=160, nphi=96, cmap="inferno_r")
        return titulo, escena

    escenas = [preparar(*caso) for caso in casos]

    altura = max(1e-10, max(escena.build_surface()[2].max() for _, escena in escenas))
    radio = max(escena.build_surface()[0].max() for _, escena in escenas)

    anim = None
    superficies = []

    if evolucion is not None:
        tiempos, valores = evolucion
        factores = valores / valores[0]

        altura *= factores.max()
        radio *= factores.max()

        texto = fig.text(0.5, 0.055, "", ha="center", color="white", fontsize=13)

    for i, (titulo, escena) in enumerate(escenas, 1):
        ax = fig.add_subplot(1, len(casos), i, projection="3d", facecolor=fig.get_facecolor())

        ## Superficie estática

        if evolucion is None or len(tiempos) == 1:
            escena.draw(ax=ax, show=False, title=None, show_legend=False, elev=26, azim=-55, surface_alpha=0.94, malla=None if save else MALLA_COMPARACION)
            ax.plot_wireframe(*escena.build_surface(), rstride=10, cstride=8, linewidth=0.35, color="white", alpha=0.28)

        ## Superficie dinámica

        else:
            ax.view_init(elev=26, azim=-55)
            
            filas, columnas = ((48, 72) if save else MALLA_COMPARACION)
            p = np.linspace(0, escena.nq - 1, filas, dtype=int)
            q = np.linspace(0, escena.nphi - 1, columnas, dtype=int)

            X, Y, Z = [v[np.ix_(p, q)] for v in escena.build_surface()]

            superficie = ax.plot_surface(X, Y, Z, cmap="inferno_r", rstride=1, cstride=1, edgecolor=(1, 1, 1, 0.25), linewidth=0.45)
            P = np.stack((X, Y, Z), axis=-1)
            caras = np.stack((P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[1:, :-1]), axis=2)
            superficies.append((superficie, caras.reshape(-1, 4, 3)))

        ## Escala común
        ax.set(xlim=(-radio, radio), ylim=(-radio, radio), zlim=(0, altura))
        ax.set_box_aspect((2 * radio, 2 * radio, altura), zoom=1.15)
        ax.set_axis_off()
        ax.set_title(titulo, color="white", fontsize=14)

    ## Evolución temporal

    if evolucion is not None:
        def actualizar(j):
            """Actualiza las superficies y el rótulo temporal del cuadro j."""
            for superficie, caras in superficies:
                superficie.set_verts(caras * factores[j])

            texto.set_text(f"t = {tiempos[j]:.2f} a(t) = {valores[j]:.3f}")

        actualizar(0)

        if len(tiempos) > 1:
            anim = FuncAnimation(fig, actualizar, frames=len(tiempos), interval=1000 / FPS, blit=False, cache_frame_data=False)

    return finalizar(fig, nombre, anim=anim, save=save, show=show)


## Diferentes métricas

def metricas(**opciones):
    """Compara Schwarzschild, Reissner–Nordström y Hayward con la misma masa."""
    casos = [
        ("Schwarzschild", Schwarzschild(1.0), 2.001, 4), 
        ("Reissner–Nordström · Q = 0.8",ReissnerNordstrom(1.0, 0.8), 1.601, 4),
        ("Hayward · ℓ = 0.6", Hayward(1.0, 0.6), 1.77125, 4),
        ]
    return comparar(casos, "comparacion_metricas", **opciones)


## Hayward

def hayward(**opciones):
    """Muestra cómo cambia la sección de Hayward al variar la escala del núcleo."""
    casos = [
        ("ℓ = 0", Hayward(1.0, 0.0), 2.001, 4),
        ("ℓ = 0.6", Hayward(1.0, 0.6), 1.77125, 4),
        ("ℓ = 1", Hayward(1.0, 1.0), 0.001, 1),
    ]

    return comparar(casos, "comparacion_hayward", **opciones)


## Kerr

def kerr(**opciones):
    """Compara secciones ecuatoriales de Kerr para tres valores del giro."""
    casos = [(f"a = {a}", Kerr(1.0, a), 1 + np.sqrt(1 - a**2) + 0.001, 4) for a in (0.0, 0.7, 0.99)]

    return comparar(casos, "comparacion_kerr", **opciones)


## Geometrías FLRW

def flrw(t0=0.0, *, a=lambda t: 1 + t / 10, ani=False, tf=10.0, frames=180, save=False, show=True):
    """Compara las tres curvaturas espaciales de FLRW con el mismo factor de escala.

    Con ani=True se muestrea a(t) entre t0 y tf. Sus valores deben ser finitos
    y positivos en todos los cuadros.
    """

    casos = [
        ("Cerrado  (k = +1)", FLRW(1, a), 0.001, 1, 1),
        ("Plano  (k = 0)", FLRW(0, a), 0.001, 1, 1),
        ("Abierto  (k = -1)", FLRW(-1, a), 0.001, 1, -1),
    ]

    metrica = casos[0][1]

    tiempos = (np.linspace(t0, tf, frames) if ani else np.array([t0]))
    funcion = sp.lambdify(metrica.coords[0], metrica.params["a"], "numpy")
    valores = np.broadcast_to(np.asarray(funcion(tiempos), dtype=float), tiempos.shape)

    if (not np.all(np.isfinite(valores)) or np.any(valores <= 0)):
        raise ValueError("El factor de escala debe ser finito y positivo.")

    return comparar(casos, "comparacion_flrw", rmax=0.95, t0=t0, evolucion=(tiempos, valores), save=save, show=show)


## Visualización

if __name__ == "__main__":

    # metricas()
    hayward()
    # kerr()
    # flrw(ani=True, a=lambda t: sp.exp(t / 10), tf=10, frames=300)
