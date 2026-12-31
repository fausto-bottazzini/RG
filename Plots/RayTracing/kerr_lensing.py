"""Lente gravitacional de Kerr con un único mapa de rayos para distintos fondos."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hashlib import sha256
from tempfile import NamedTemporaryFile
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import config
from Plots.RayTracing._kerr import SALIDA, TEXTURAS, preparar_fondo
from Solver.kerr import mapa_cielo


def obtener_mapa(a, inclinacion, resolucion, radio, fov, cache=True):
    """Recupera o calcula las direcciones de escape sin incluir la textura en la clave."""
    if not cache:
        return mapa_cielo(a, inclinacion, resolucion, radio=radio, fov=fov)

    carpeta = Path(__file__).resolve().parents[2] / config.CACHE_DIR / "kerr_cielo"
    clave = ("v1", float(a), float(inclinacion), tuple(map(int, resolucion)), float(radio), float(fov), 1000.)
    ruta = carpeta / (sha256(repr(clave).encode()).hexdigest()[:24] + ".npz")
    if ruta.is_file():
        with np.load(ruta, allow_pickle=False) as archivo:
            if "paso" not in archivo.files or int(archivo["paso"]) == 1:
                return archivo["mapa"]  # Se omiten los mapas parciales de la versión anterior.

    mapa = mapa_cielo(a, inclinacion, resolucion, radio=radio, fov=fov)
    carpeta.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=carpeta, suffix=".tmp", delete=False) as temporal:
        tmp = Path(temporal.name)
    try:
        with tmp.open("wb") as destino:
            np.savez(destino, mapa=mapa)
        tmp.replace(ruta)
    finally:
        tmp.unlink(missing_ok=True)
    return mapa


def main(a=0.9, inclinacion=77., resolucion=(576, 576), radio=35., fov=57., fondo=None, save=False, show=True, *, fondos=None, cache=True):
    """Proyecta uno o varios fondos sobre el mismo mapa de Kerr.

    Elegí fondo para una imagen o fondos para una secuencia de nombres.
    La inclinación se mide desde el eje de giro en grados y la resolución
    se da como (ancho, alto). Con save=True se escribe un PNG por fondo.
    """
    if fondo is not None and fondos is not None:
        raise ValueError("Usá fondo o fondos, no ambos.")
    if fondos is None:
        fondos = "cielo" if fondo is None else fondo
    if isinstance(fondos, str):
        fondos = (fondos,)
    fondos = tuple(dict.fromkeys(fondos))
    opciones = (*TEXTURAS, "grilla_esferica")
    if not fondos or any(nombre not in opciones for nombre in fondos):
        raise ValueError(f"Elegí uno o más fondos entre {', '.join(opciones)}.")

    inicio = perf_counter()
    mapa = obtener_mapa(a, inclinacion, resolucion, radio, fov, cache)
    alto, ancho = mapa.shape[:2]
    print(f"Mapa de Kerr {ancho} × {alto} en {perf_counter()-inicio:.3f} s")
    planos = mapa.reshape(-1, 3)
    escape = np.any(planos != 0, axis=1)
    vectores = planos[escape]
    del mapa, planos

    if save:
        SALIDA.mkdir(parents=True, exist_ok=True)
    for nombre in fondos:
        inicio = perf_counter()
        rgb, firmar = preparar_fondo(nombre, (ancho, alto), escape, vectores)
        imagen = firmar(rgb)
        if save:
            Image.fromarray(imagen).save(SALIDA / f"kerr_{nombre}.png")
        elif show:
            fig, ax = plt.subplots(figsize=(8*ancho/max(ancho, alto), 8*alto/max(ancho, alto)))
            fig.canvas.manager.set_window_title(f"Kerr · {nombre}")
            fig.subplots_adjust(0, 0, 1, 1)
            ax.set_axis_off()
            ax.imshow(imagen, interpolation="hanning")
        print(f"{nombre} en {perf_counter()-inicio:.3f} s")

    if show and not save:
        plt.show()


if __name__ == "__main__":
    main(a=0.9, fov=37., inclinacion=77., resolucion=(2000, 2000), fondos=("cielo", "grilla_esferica"), save=False)
