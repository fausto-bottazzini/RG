"""Regresión del trazador general. Ejecutar con python benchmark_raytracing.py.

La comparación usa la referencia contigua. Para crear otra, usar --guardar
con una ruta nueva. Los números de rendimiento solo son comparables en la
misma máquina y con carga similar. No se generan imágenes.
"""
import argparse
import json
import platform
import statistics
import tracemalloc
from pathlib import Path
from time import perf_counter

import numpy as np

from Metricas.kerr import Kerr
from Plots.RayTracing import lensing
from Solver.invariantes import Invariantes
from Solver.ray_tracing import (DiskEvent, EscapeEvent, HorizonEvent, SolverRayTracing,
                                STATUS_DISK, STATUS_ESCAPE, STATUS_HORIZON)
from Visualizador.RayTracing.render import RayTracingRenderer

REFERENCIA = Path(__file__).with_suffix(".json")
R0, R_MAX, FOV = 35., 100., 57.
RTOL, ATOL = 1e-9, 1e-11
SENSOR = (16, 12)
CASOS = ("minkowski", "schwarzschild", "rn", "hayward_regular", "kerr0", "kerr", "kerr_disco")


def preparar(nombre, sensor=SENSOR):
    if nombre.startswith("kerr"):
        a = 0. if nombre == "kerr0" else 0.6
        metrica = Kerr(M=1., a=a)
        corte = 1 + np.sqrt(1 - a*a) + 1e-3
    else:
        metrica = lensing.METRICAS[nombre]
        corte = lensing.corte_interior(metrica, r0=R0, r_max=R_MAX)
    eventos = [EscapeEvent(R_MAX)]
    if corte is not None:
        eventos.insert(0, HorizonEvent(corte))
    if nombre == "kerr_disco":
        eventos.append(DiskEvent(4., 16.))
    x0, tetrada = lensing.construir_observador(metrica, R0)
    camara = lensing.construir_camara(x0, sensor, FOV)
    y0 = lensing.construir_rayos(camara, tetrada)
    solver = SolverRayTracing(metrica, rtol=RTOL, atol=ATOL)
    return solver, camara, y0, tuple(eventos)


def errores_fisicos(metrica, inicial, final):
    inv = Invariantes(metrica)
    errores = {}
    for antes, despues in zip(inicial, final):
        a, b = inv.evaluar(antes), inv.evaluar(despues)
        for clave in a:
            if clave == "carter" and not isinstance(metrica, Kerr):
                continue
            error = abs(b[clave] - a[clave]) / max(1., abs(a[clave]))
            if not np.isfinite(error):
                raise AssertionError(f"Invariante no finita: {clave}")
            errores[clave] = max(errores.get(clave, 0.), float(error))
    return errores


def comprobar(nombre, solver, camara, y0, eventos, resultado):
    estado, status = resultado.estado, resultado.status
    if not np.isfinite(estado).all() or not np.isfinite(resultado.parametro).all():
        raise AssertionError("Estado o parámetro no finito")
    escape = status == STATUS_ESCAPE
    captura = status == STATUS_HORIZON
    disco = status == STATUS_DISK
    if not np.all(escape | captura | disco) or not escape.any():
        raise AssertionError(f"Estados inesperados: {np.unique(status, return_counts=True)}")
    if disco.any() != (nombre == "kerr_disco"):
        raise AssertionError("Revisar eventos de disco")
    if captura.any() != (nombre not in ("minkowski", "hayward_regular")):
        raise AssertionError("Revisar capturas")
    np.testing.assert_allclose(estado[escape, 1], R_MAX, rtol=0, atol=1e-8)
    if captura.any():
        np.testing.assert_allclose(estado[captura, 1], eventos[0].r_stop, rtol=0, atol=1e-10)
    if disco.any():
        np.testing.assert_allclose(estado[disco, 2], np.pi/2, rtol=0, atol=1e-10)
        if not np.all((estado[disco, 1] >= 4.) & (estado[disco, 1] <= 16.)):
            raise AssertionError("Impacto fuera del disco")

    _, direcciones = RayTracingRenderer._spherical_to_cartesian(estado[escape], posiciones=False)
    d = camara.rays()
    if nombre == "minkowski":
        np.testing.assert_allclose(direcciones, d[:, [0, 2, 1]] * [1, 1, -1], atol=2e-7, rtol=0.)
    if nombre in ("schwarzschild", "kerr0"):
        b = R0 * np.hypot(d[:, 1], d[:, 2]) / np.sqrt(1 - 2/R0)
        np.testing.assert_array_equal(captura, b < 3*np.sqrt(3))

    errores = {}
    for tipo, mascara in (("escape", escape), ("captura", captura), ("disco", disco)):
        if mascara.any():
            errores[tipo] = errores_fisicos(solver.evaluator.metrica, y0[mascara], estado[mascara])
    # El horizonte y el disco usan interpolación lineal. Sus residuos se
    # informan aparte, sin confundirlos con el error del integrador en escape.
    limites = dict(norma=1e-7, energia=5e-8, momento_angular=5e-6, carter=1e-5)
    for clave, error in errores["escape"].items():
        if error > limites[clave]:
            raise AssertionError(f"{nombre}: deriva en escape de {clave} = {error:.3g}")
    return {
        "eventos": "".join(map(str, status)),
        "direcciones": direcciones.round(9).tolist(),
        "impactos": estado[disco][:, [1, 3]].round(9).tolist(),
        "errores": errores,
        "pasos": int(resultado.pasos_aceptados.sum() + resultado.pasos_rechazados.sum()),
    }


def comprobar_centro():
    # El sensor par del benchmark no incluye el rayo radial exacto.
    metrica = lensing.METRICAS["hayward_regular"]
    x0, tetrada = lensing.construir_observador(metrica, R0)
    camara = lensing.construir_camara(x0, (3, 3), FOV)
    res = lensing.trazar_completo(metrica, camara, tetrada, (EscapeEvent(R_MAX),))
    np.testing.assert_array_equal(res.status, STATUS_ESCAPE)
    pos, direc = RayTracingRenderer.escapes(res)
    np.testing.assert_allclose(pos[4], [-R_MAX, 0., 0.], atol=1e-8, rtol=0.)
    np.testing.assert_allclose(direc[4], [-1., 0., 0.], atol=1e-10, rtol=0.)


def medir(nombre, repeticiones, memoria):
    solver, camara, y0, eventos = preparar(nombre)

    def integrar():
        return solver.resolver(y0, eventos=eventos, progress=False)

    # Fuera del cronómetro, incluye los buffers de RK45 en el pico.
    pico = None
    if memoria:
        tracemalloc.start()
        try:
            resultado = integrar()
            pico = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    else:
        resultado = integrar()
    datos = comprobar(nombre, solver, camara, y0, eventos, resultado)
    del resultado
    tiempos = []
    for _ in range(repeticiones):
        inicio = perf_counter()
        resultado = integrar()
        tiempos.append(perf_counter() - inicio)
        np.testing.assert_array_equal(resultado.status, list(map(int, datos["eventos"])))
        del resultado
    datos.update(segundos=statistics.median(tiempos), muestras=tiempos, pico_bytes=pico)
    return datos


def comparar(nombre, actual, referencia):
    if actual["eventos"] != referencia["eventos"]:
        raise AssertionError(f"{nombre}: cambió la clasificación por píxel")
    for clave in ("direcciones", "impactos"):
        np.testing.assert_allclose(actual[clave], referencia[clave], rtol=0., atol=1e-6,
                                   err_msg=f"{nombre}: cambió {clave}")
    for tipo, errores in referencia["errores"].items():
        for clave, previo in errores.items():
            error = actual["errores"][tipo][clave]
            if error > 1.25 * previo + 1e-8:
                raise AssertionError(f"{nombre}: aumentó la deriva de {clave} en {tipo} "
                                     f"({previo:.3g} -> {error:.3g})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeticiones", type=int, default=3)
    parser.add_argument("--memoria", action="store_true",
                        help="Medir el pico de asignaciones con tracemalloc (lento)")
    grupo = parser.add_mutually_exclusive_group()
    grupo.add_argument("--guardar", type=Path, help="Crear referencia nueva sin sobrescribir")
    grupo.add_argument("--referencia", type=Path, default=REFERENCIA)
    opciones = parser.parse_args()
    if opciones.repeticiones < 1:
        parser.error("Se necesita al menos una repetición.")
    if opciones.guardar and opciones.guardar.exists():
        parser.error("La referencia ya existe. Elegí otra ruta.")
    config = dict(sensor=list(SENSOR), r0=R0, r_max=R_MAX, fov=FOV, rtol=RTOL, atol=ATOL)
    base = None
    if not opciones.guardar:
        base = json.loads(opciones.referencia.read_text(encoding="utf8"))
        if base["config"] != config:
            parser.error("La configuración difiere de la referencia.")
    casos = {}
    print("Caso              Mediana    Pico    Cambio tiempo / memoria")
    for nombre in CASOS:
        datos = medir(nombre, opciones.repeticiones, opciones.memoria or opciones.guardar is not None)
        casos[nombre] = datos
        pico = f'{datos["pico_bytes"]/1024:5.0f} KiB' if datos["pico_bytes"] else "        -"
        cambio = ""
        if base:
            ref = base["casos"][nombre]
            comparar(nombre, datos, ref)
            dt = datos["segundos"]/ref["segundos"] - 1
            cambio = f"{dt:+7.1%}"
            dm = 0.
            if opciones.memoria:
                dm = datos["pico_bytes"]/ref["pico_bytes"] - 1
                cambio += f" / {dm:+7.1%}"
            if max(dt, dm) > 0.10:
                cambio += "  REVISAR"
        print(f'{nombre:16} {datos["segundos"]:6.3f}s  {pico}  {cambio}',
              flush=True)
    comparar("Kerr a=0", casos["kerr0"], casos["schwarzschild"])
    comprobar_centro()
    print("OK: eventos, centro regular, direcciones de escape e impactos.")
    print("Residuos máximos al final de cada tipo de rayo de Kerr con disco")
    for tipo, errores in casos["kerr_disco"]["errores"].items():
        print(f"{tipo:9}", "  ".join(f"{k}={v:.2e}" for k, v in errores.items()))
    if opciones.guardar:
        informe = dict(config=config, python=platform.python_version(), numpy=np.__version__,
                       plataforma=platform.system(), casos=casos)
        with opciones.guardar.open("x", encoding="utf8") as archivo:
            json.dump(informe, archivo, allow_nan=False)
            archivo.write("\n")


if __name__ == "__main__":
    main()
