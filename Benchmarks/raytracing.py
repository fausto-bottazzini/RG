"""Medición de tiempos y memoria de los trazadores de CPU sin componer imágenes."""

import argparse
import json
import platform
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter
import tracemalloc

import numpy as np

from Benchmarks.casos import ATOL, CASOS, FOV, R0, R_MAX, RTOL, SENSOR, preparar
from Plots.RayTracing import lensing
from Solver.kerr import mapa_cielo, mapa_disco
from Solver.ray_tracing import STATUS_DISK, STATUS_ESCAPE, STATUS_HORIZON


OPTIMIZADOS = ("orbital", "cielo_kerr", "disco_kerr")


def preparar_medicion(nombre, sensor):
    """Devuelve una llamada sin argumentos que ejecuta el trazado o genera el mapa de Kerr."""
    if nombre in ("cielo_kerr", "disco_kerr"):
        params = dict(a=.6, inclinacion=77., resolucion=sensor, radio=R0, fov=FOV, r_max=R_MAX)
        if nombre == "cielo_kerr":
            return partial(mapa_cielo, **params)
        return partial(mapa_disco, **params, r_in=4., r_out=16.)

    caso = "schwarzschild" if nombre == "orbital" else nombre
    solver, camara, y0, eventos = preparar(caso, sensor)
    if nombre == "orbital":
        metrica = solver.evaluator.metrica
        _, tetrada = lensing.construir_observador(metrica, R0)
        return partial(lensing.trazar_orbital, metrica, camara, tetrada, eventos=eventos, posiciones=False)
    return partial(solver.resolver, y0, eventos=eventos, progress=False)


def medir(trazar, repeticiones, memoria):
    """Mide la mediana tras el calentamiento y, en una pasada aparte, el pico de tracemalloc."""
    trazar()  # Compilar Numba e inicializar los buffers antes de medir.
    muestras = []
    for _ in range(repeticiones):
        inicio = perf_counter()
        resultado = trazar()
        muestras.append(perf_counter() - inicio)
        if hasattr(resultado, "status") and not np.isin(resultado.status, (STATUS_ESCAPE, STATUS_HORIZON, STATUS_DISK)).all():
            raise RuntimeError("Hay rayos sin resolver. No se puede comparar este tiempo.")
        del resultado

    pico = None
    if memoria:
        tracemalloc.start()
        try:
            trazar()
            pico = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    return dict(segundos=median(muestras), muestras=muestras, pico_bytes=pico)


def main():
    """Selecciona los casos y compara las mediciones locales o las guarda para otra sesión."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caso", choices=CASOS + OPTIMIZADOS, action="append", help="Caso a medir. Se puede repetir. Por defecto se ejecutan todos.")
    parser.add_argument("--sensor", type=int, nargs=2, default=SENSOR, metavar=("ANCHO", "ALTO"))
    parser.add_argument("--repeticiones", type=int, default=3)
    parser.add_argument("--memoria", action="store_true", help="Medir aparte el pico de tracemalloc")
    grupo = parser.add_mutually_exclusive_group()
    grupo.add_argument("--guardar", type=Path, help="Guardar tiempos locales en un archivo nuevo")
    grupo.add_argument("--referencia", type=Path, help="Comparar con una medición local anterior")
    args = parser.parse_args()
    if args.repeticiones < 1 or min(args.sensor) < 2 or any(n % 2 for n in args.sensor):
        parser.error("Usá dimensiones pares positivas y al menos una repetición.")
    if args.guardar and args.guardar.exists():
        parser.error("El archivo ya existe. Elegí otro nombre.")

    config = dict(sensor=list(args.sensor), radio=R0, fov=FOV, r_max=R_MAX, rtol=RTOL, atol=ATOL)
    casos = args.caso or CASOS + OPTIMIZADOS
    anterior = None
    if args.referencia:
        anterior = json.loads(args.referencia.read_text(encoding="utf8"))
        if anterior.get("config") != config or not set(casos).issubset(anterior["casos"]):
            parser.error("Se necesita una medición con la misma configuración y los casos elegidos.")

    datos = {}
    print(f"Sensor {args.sensor[0]} × {args.sensor[1]} · {args.repeticiones} repeticiones")
    print("Caso                Mediana     Pico adicional    Cambio de tiempo / memoria")
    for nombre in casos:
        trazar = preparar_medicion(nombre, tuple(args.sensor))
        actual = medir(trazar, args.repeticiones, args.memoria)
        datos[nombre] = actual
        pico = actual["pico_bytes"]
        memoria = f"{pico/1024:.0f} KiB" if pico is not None else "-"
        cambio = ""
        if anterior:
            ref = anterior["casos"][nombre]
            cambio = f'{actual["segundos"]/ref["segundos"] - 1:+.1%}'
            if pico is not None and ref["pico_bytes"]:
                cambio += f' / {pico/ref["pico_bytes"] - 1:+.1%}'
        print(f'{nombre:<18} {actual["segundos"]:8.4f}s {memoria:>16}    {cambio}', flush=True)
        del trazar
    if args.guardar:
        informe = dict(config=config, python=platform.python_version(), numpy=np.__version__, plataforma=platform.system(), casos=datos)
        with args.guardar.open("x", encoding="utf8") as archivo:
            json.dump(informe, archivo, indent=2, allow_nan=False)
            archivo.write("\n")


if __name__ == "__main__":
    main()
