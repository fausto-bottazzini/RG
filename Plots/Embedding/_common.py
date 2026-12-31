"""Preparación, integración y exportación de escenas de embedding ecuatorial."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import writers

from Solver.solver import SolverGeodesica
from Solver.invariantes import Condiciones
from Visualizador.embedding import Embedding
from Visualizador.escena import EscenaEmbedding


SALIDA = Path(__file__).resolve().parents[1] / "graficos"

MALLA_PREVIEW =   (32, 48)  # Resolución de la malla en la vista previa.
MALLA_COMPARACION = (13, 25)

FPS = 30
BLIT = True

def limite_radial(r_limite, sentido):
    """Crea un evento terminal para cruces crecientes (+1) o decrecientes (-1) de r_limite."""

    def evento(lam, y):
        """Devuelve la distancia radial con signo cuya raíz detiene la integración."""
        return y[1] - r_limite

    evento.terminal = True
    evento.direction = sentido

    return evento


def crear_escena(metrica, rmin, rmax, *, power=4, signo_z=1, t0=0.0, **vista):
    """Fija t = t0 y theta = pi/2 y construye la escena entre rmin y rmax."""
    vista.setdefault("figsize", (9, 7))
    embedding = Embedding(metrica, fijas={0: t0, 2: np.pi / 2}, signo_z=signo_z)
    return EscenaEmbedding(embedding, rmin, rmax, power=power, **vista)


def agregar_geodesicas(escena, datos, *, tipo, lambda_max, **estilo):
    """Normaliza e integra las condiciones (r, dr/dλ, dphi/dλ, nombre) de cada curva.

    La integración termina al salir del dominio de la superficie o alcanzar
    lambda_max. Las trayectorias se incorporan a la escena recibida.
    """

    metrica = escena.embedding.metrica
    solver = SolverGeodesica(metrica)
    condiciones = Condiciones(metrica)
    eventos = (limite_radial(escena.qmin, -1), limite_radial(escena.qmax, +1))
    colores = ("#65E6FF", "#FFD166", "#FF829E", "#A7F3AD")

    for i, (r, vr, vphi, nombre) in enumerate(datos):
        if not escena.qmin <= r <= escena.qmax:
            raise ValueError(f"{nombre} comienza fuera de la superficie.")

        x = np.array([escena.embedding.fijas[0], r, np.pi / 2, 0.0])
        u = condiciones.normalizar(x, [1.0, vr, 0.0, vphi], tipo=tipo, signo=+1)

        resultado = solver.resolver(x, u, (0.0, lambda_max), eventos=eventos, max_step=lambda_max / 1000)

        if not resultado.success:
            raise RuntimeError(f"{nombre}: {resultado.message}")

        opciones = {"color": colores[i % len(colores)], **estilo}

        escena.add_geodesica(resultado, nombre=nombre, **opciones)


def finalizar(fig, nombre, *, anim=None, save=False, show=True):
    """Exporta PNG o MP4 según haya animación y devuelve el par (figura, animación)."""

    if save:
        SALIDA.mkdir(parents=True, exist_ok=True)

        if anim is None:
            fig.savefig(SALIDA / f"{nombre}.png", dpi=180, facecolor=fig.get_facecolor())

        else:
            with plt.rc_context():
                if not writers.is_available("ffmpeg"):
                    import imageio_ffmpeg
                    plt.rcParams["animation.ffmpeg_path"] = (imageio_ffmpeg.get_ffmpeg_exe())

                anim.save(SALIDA / f"{nombre}.mp4", writer="ffmpeg", fps=FPS, dpi=100, bitrate=8000)

    if show:
        plt.show()
    return fig, anim


def presentar(escena, nombre, *, ani=False, save=False, show=True, frames=600, estela=50, elev=30, azim=-55, alpha=0.7):
    """Configura la cámara y la malla para una vista estática o animada de las trayectorias."""

    fig, ax = escena.ensure_axes()
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
    ax.set_axis_off()

    vista = dict(title=None, show=False, show_legend=False, elev=elev, azim=azim, surface_alpha=alpha, malla=None if save else MALLA_PREVIEW)

    anim = None
    if ani:
        anim = escena.animate(frames=frames, interval=1000 / FPS, trail_length=estela, blit=BLIT and not save, **vista)
    else:
        escena.draw(**vista)

    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_box_aspect([max(np.ptp(v), 1e-10) for v in escena.build_surface()], zoom=1.55)
    
    return finalizar(fig, nombre, anim=anim, save=save, show=show)
