"""Ejemplos de geodésicas ecuatoriales proyectadas sobre superficies de embedding."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Metricas.schwarzschild import Schwarzschild
from Metricas.hayward import Hayward
from Metricas.reissner_nordstrom import ReissnerNordstrom
from Metricas.kerr import Kerr
from Metricas.de_sitter import DeSitter
from Metricas.FLRW import FLRW

from Plots.Embedding._common import (crear_escena, agregar_geodesicas, presentar)

## Schwarzschild

def schwarzschild_orbitas(**opciones):
    """Muestra órbitas y una caída radial desde distintos radios en Schwarzschild."""
    escena = crear_escena(Schwarzschild(1.0), 2.001, 100.0, nq=160, nphi=72, cmap="gist_heat_r")
    datos = [
        (10.0, 0.0, 0.037, "Órbita casi circular"),
        (30.0, -0.025, 0.0045, "Precesión"),
        (50.0, 0.0, 0.0, "Caída radial"),
        (70.0, 0.0, 0.000799, "Trayectoria exterior"),
    ]
    agregar_geodesicas(escena, datos, tipo="timelike", lambda_max=5000, linewidth=1.5, particle_size=7)
    return presentar(escena, "sch_orbitas", azim=-130, **opciones)


def schwarzschild_lensing(**opciones):
    """Compara la desviación de cuatro rayos con diferentes velocidades azimutales."""
    escena = crear_escena(Schwarzschild(1.0), 2.001, 200.0, nq=160, nphi=72, cmap="inferno_r")
    datos = [
        (170.0, -0.1, 0.00005, "Rayo 1"),
        (170.0, -0.1, 0.00008, "Rayo 2"),
        (170.0, -0.1, -0.00005, "Rayo 3"),
        (170.0, -0.1, -0.00008, "Rayo 4"),
    ]
    agregar_geodesicas(escena, datos, tipo="null", lambda_max=5100, color="khaki", linewidth=1.3, particle_size=7)
    return presentar(escena, "sch_lensing", elev=45, azim=-90, estela=500, **opciones)


## Comparación de órbitas

def orbitas(metrica, rmin, nombre, **opciones):
    """Proyecta dos geodésicas temporales con velocidades azimutales iniciales opuestas."""
    escena = crear_escena(metrica, rmin, 16.0, nq=140, nphi=72, cmap="inferno_r")
    datos = [
        (12.0, -0.045, 0.026, "Prógrada"),
        (12.0, -0.045, -0.026, "Retrógrada"),
    ]
    agregar_geodesicas(escena, datos, tipo="timelike", lambda_max=350, linewidth=1.7, particle_size=9)
    return presentar(escena, nombre, estela=160, **opciones)


## Otras métricas

def hayward_orbitas(**opciones):
    """Compara las dos trayectorias en el exterior de la geometría de Hayward."""
    return orbitas(Hayward(1.0, 0.6), 1.77125, "hayward_orbitas", **opciones)

def rn_orbitas(**opciones):
    """Compara las órbitas en Reissner–Nordström con Q = 0.8 y M = 1."""
    return orbitas(ReissnerNordstrom(1.0, 0.8), 1.601, "rn_orbitas", **opciones)

def kerr_orbitas(**opciones):
    """Contrasta una órbita prógrada y otra retrógrada en Kerr con a = 0.9."""
    return orbitas(Kerr(1.0, 0.9), 1.437, "kerr_orbitas", **opciones)


## Minkowski y geometrías cosmológicas

def cosmologia(modelo, *, tipo="timelike", a=lambda t: 1 + t / 10, t0=0.0, **opciones):
    """Proyecta una trayectoria temporal o nula sobre la sección espacial de tiempo t0.

    modelo admite minkowski, ds, ads y las geometrías FLRW cerrado, plano o abierto.
    En FLRW la geodésica evoluciona con a(t) y la superficie se fija en t0.
    """
    if modelo in ("minkowski", "ds", "ads"):
        Lambda = {"minkowski": 0.0, "ds": 0.006, "ads": -0.006}[modelo]
        metrica = DeSitter(Lambda)
        signo = -1 if Lambda < 0 else 1
        rmax = 15.0
        limite = 65.0

        if tipo == "timelike":
            inicial = (12.0, -0.65, 0.026)
        else:
            inicial = (13.5, -0.85, 0.0285)

    else:
        k = {"cerrado": 1, "plano": 0, "abierto": -1}[modelo]
        metrica = FLRW(k=k, a=a)
        signo = -1 if k < 0 else 1
        rmax = 0.9
        limite = 6.0

        if tipo == "timelike":
            inicial = (0.7, -0.4, 0.45)
        else:
            inicial = (0.7, -0.6, -0.4)

    escena = crear_escena(metrica, 0.001, rmax, power=1, signo_z=signo, t0=t0, nq=160, nphi=72, cmap="inferno_r")
    agregar_geodesicas(escena, [(*inicial, tipo)], tipo=tipo, lambda_max=limite)
    return presentar(escena, f"{modelo}_{tipo}", frames=300, estela=150, **opciones)

## Visualización

if __name__ == "__main__":

    ## Agujeros negros

    # schwarzschild_orbitas(ani=True)
    # schwarzschild_lensing(ani=True)
    hayward_orbitas(ani=True)
    # rn_orbitas(ani=True)
    # kerr_orbitas(ani=True)

    ## Minkowski

    # cosmologia("minkowski", ani=True)

    ## De Sitter

    # cosmologia("ds", ani=True)
    # cosmologia("ads", ani=True)

    ## FLRW

    # cosmologia("cerrado", a=lambda t: 1 + t / 5, t0=2.0, ani=True)
    # cosmologia("plano", ani=True)
    # cosmologia("abierto", ani=True)
