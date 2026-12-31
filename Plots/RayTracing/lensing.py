"""Lentes gravitacionales para métricas estáticas en coordenadas esféricas.

El trazado puede integrar cada rayo o aprovechar la simetría orbital.
Para animar la vista se reutilizan los rayos y se rota el cielo.
"""

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt

from Metricas.de_sitter import DeSitter
from Metricas.FLRW import FLRW
from Metricas.reissner_nordstrom import ReissnerNordstrom
from Metricas.schwarzschild import Schwarzschild
from Metricas.hayward import Hayward
from Solver.orbital import corte_interior
from Solver.ray_tracing import (SolverRayTracing, EscapeEvent, HorizonEvent)
from Tensores.metrica import Metrica
from Tensores.operaciones import (tetrada_obs, transformar_vector)
from Visualizador.RayTracing.cam import Camara
from Visualizador.RayTracing.cielo import Cielo, preparar_cuadros, guardar_video, mostrar_cuadros
from Visualizador.RayTracing.background import GridBackground, grilla_esferica
from Visualizador.RayTracing.render import RayTracingRenderer
from Visualizador.RayTracing.simetria import trazar_orbital

## Opciones de la escena
METRICA = "schwarzschild"
FONDO = "cielo"  # cielo, gaia, estrellas, grilla_esferica, grilla
ANIMAR = False
RESOLUCION = (2048, 2048)  # Tamaño final del PNG o de cada cuadro del MP4.
SS = 2  # Muestras por eje. Cada píxel promedia SS² rayos.
FOV = 57.
R0 = 35.
FPS = 60
SEGUNDOS = 30
HILOS_FFMPEG = 2  # Hilos del codificador H.264

M = 1.0
METRICAS = {
    "schwarzschild": Schwarzschild(M=M),
    "rn": ReissnerNordstrom(M=M, Q=0.8),
    "hayward": Hayward(M=M, ell=0.6),
    "hayward_regular": Hayward(M=M, ell=1.0),
    "minkowski": DeSitter(Lambda=0.0),  # Coordenadas esféricas
    "ds": DeSitter(Lambda=1e-4),
    "ads": DeSitter(Lambda=-1e-4),
    "flrw_cerrado": FLRW(k=5e-5, a=1),  # Con k positivo, r_max debe ser menor que 1/√k.
    "flrw_plano": FLRW(k=0, a=1),
    "flrw_abierto": FLRW(k=-5e-5, a=1),
}

CARPETA_FONDOS = Path(__file__).with_name("fondos")
TEXTURAS = {
    "cielo": CARPETA_FONDOS / "eso0932a.jpg",
    "gaia": CARPETA_FONDOS / "starmap_2020_4k.webp",
    "estrellas": CARPETA_FONDOS / "hiptyc_2020_4k.webp",
}
FONDOS = (*TEXTURAS, "grilla_esferica", "grilla")

## Radios de escape y grilla plana
R_MAX = 100.
R_MAX_CIELO = 10000.  # Para el cielo interesa la dirección asintótica.
BACKGROUND_DISTANCE = 100.
BACKGROUND_EXTENT = 60.
GRID_SPACING = 10.
RTOL = 1e-9
ATOL = 1e-11


## Cámara y condiciones iniciales

def construir_observador(metrica, r0=R0):
    """Construye la posición y la tétrada de un observador estático en el ecuador."""
    x0 = np.array([0., r0, np.pi/2, 0.])
    gtt = metrica.numeric("metric").evaluar_componente((0, 0), *x0)
    if not np.isfinite(gtt) or gtt >= 0:
        raise ValueError("La cámara debe estar en una región estática.")
    u = np.array([1/np.sqrt(-gtt), 0., 0., 0.])
    return x0, tetrada_obs(metrica, x0, u)


def construir_camara(x0, resolucion=RESOLUCION, fov=FOV):
    """Apunta la cámara hacia el centro con un campo visual vertical fov en grados."""
    if not 0 < fov < 180:
        raise ValueError("El FOV debe estar entre 0 y 180 grados.")
    return Camara(resolucion, np.radians(fov), x0,
                  foward=(-1., 0., 0.), up=(0., 0., 1.))


def construir_rayos(camara, tetrada):
    """Transforma los rayos locales en filas de posición y vector tangente de ocho componentes."""
    y0 = np.empty((camara.width * camara.height, 8))
    y0[:, :4] = camara.posicion
    y0[:, 4:] = transformar_vector(tetrada, camara.rays_local())
    return y0


def trazar_completo(metrica, camara, tetrada, eventos):
    """Integra los rayos en cuatro dimensiones y trata aparte el paso por un centro regular.

    Para el rayo radial exacto se calcula por cuadratura el tramo hasta el punto
    antipodal del mismo radio, evitando la singularidad de coordenadas en r = 0.
    """
    solver = SolverRayTracing(metrica, rtol=RTOL, atol=ATOL)
    y0 = construir_rayos(camara, tetrada)
    cruza_centro = (camara.width % 2 and camara.height % 2
                    and not any(isinstance(e, HorizonEvent) for e in eventos))
    if cruza_centro:
        from scipy.integrate import quad_vec
        centro = len(y0)//2
        r0 = camara.posicion[1]
        g = metrica.numeric("metric")
        energia = -1 / y0[centro, 4]

        def radial(r):
            """Devuelve los integrandos radiales del tiempo coordenado y del parámetro afín."""
            valores = g.evaluar(0., r, np.pi/2, 0.)
            a, b = -valores[0, 0], valores[1, 1]
            return np.array([-np.sqrt(b/a), np.sqrt(a*b)/energia])

        dt, dl = 2 * quad_vec(radial, 0., r0)[0]
        y0[centro, 0] += dt
        y0[centro, 3] += np.pi  # Punto antipodal del mismo radio.
        y0[centro, 5] *= -1
        y0[centro, 6:] = 0.
    resultado = solver.resolver(y0, eventos=eventos, progress=False)
    if cruza_centro:
        resultado.parametro[centro] += dl
    return resultado


## Fondo y cortes radiales

def crear_fondo(fondo, textura, giro, fase, credito):
    """Construye una grilla plana o un cielo esférico con la orientación y el crédito elegidos."""
    if fondo not in FONDOS:
        raise ValueError(f"Fondo desconocido {fondo!r}. Opciones: {', '.join(FONDOS)}")
    if textura is not None and fondo != "cielo":
        raise ValueError("Para usar una textura propia elegí el fondo cielo.")
    if fondo == "grilla":
        return GridBackground(distance=BACKGROUND_DISTANCE, extent=BACKGROUND_EXTENT,
                              spacing=GRID_SPACING)

    if fondo == "grilla_esferica":
        textura = grilla_esferica()
    elif textura is None:
        textura = TEXTURAS[fondo]
    if giro is None:
        giro = 0. if fondo == "grilla_esferica" else 24.
    if fase is None:
        fase = 94. if fondo == "gaia" else 0.
    return Cielo(textura, giro=giro, fase=fase, credito=credito)


def eventos_radiales(metrica, r0, r_max, r_stop, fondo):
    """Fija el radio de escape según el fondo y añade el corte interior cuando corresponde."""
    if r_max is None:
        if isinstance(fondo, GridBackground):
            r_max = min(R_MAX, fondo.distance)
        elif isinstance(metrica, (Schwarzschild, Hayward, ReissnerNordstrom)):
            r_max = R_MAX_CIELO
        else:
            r_max = R_MAX
    if isinstance(fondo, GridBackground) and r_max > fondo.distance:
        raise ValueError("El radio de escape no puede superar la distancia al plano.")
    r_stop = corte_interior(metrica, r0=r0, r_max=r_max, r_stop=r_stop)
    escape = EscapeEvent(r_max)
    if r_stop is None:
        return (escape,)
    return HorizonEvent(r_stop), escape


def validar_salida(resolucion, ss, animar, fps, segundos, save):
    """Comprueba resolución, sobremuestreo y duración y devuelve la cantidad de cuadros."""
    if len(resolucion) != 2 or any(type(d) is not int or d < 2 for d in resolucion):
        raise ValueError("La resolución debe tener dos enteros de al menos 2.")
    if type(ss) is not int or ss < 1:
        raise ValueError("SS debe ser un entero positivo.")
    if not animar:
        return 1
    if save and any(d % 2 for d in resolucion):
        raise ValueError("Usá dimensiones pares para MP4.")
    if not np.isfinite(fps*segundos) or fps < 1 or round(fps*segundos) < 2:
        raise ValueError("Revisá los fps y la duración.")
    return round(fps*segundos)


def main(save=False, show=True, *, simetria=True, metrica=METRICA,
         r0=R0, r_max=None, r_stop=None, fondo=None, animar=ANIMAR,
         textura=None, resolucion=RESOLUCION, fov=FOV, ss=SS,
         giro=None, fase=None, fps=FPS, segundos=SEGUNDOS, credito=None,
         hilos_ffmpeg=HILOS_FFMPEG, devolver=True):
    """Traza una imagen o una vuelta completa de la cámara a radio fijo.

    resolucion indica el tamaño final (ancho, alto). Cada píxel promedia ss²
    muestras. Con simetria=True se aplica la reducción orbital. La animación
    requiere un fondo esférico y reutiliza las direcciones de escape.

    Guardar tiene prioridad sobre mostrar. Con devolver=True se devuelven la
    primera imagen RGB en [0, 1] y los datos del trazado.
    """
    if isinstance(metrica, str):
        clave = metrica
        if clave not in METRICAS:
            raise ValueError(f"Métrica desconocida {clave!r}. Opciones: {', '.join(METRICAS)}")
        metrica = METRICAS[clave]
    elif isinstance(metrica, Metrica):
        clave = type(metrica).__name__.lower()
    else:
        raise TypeError("Usá una clave de METRICAS o una instancia de Metrica.")

    if fondo is None:
        fondo = "cielo" if textura is not None else FONDO
    if animar and fondo == "grilla":
        raise ValueError("Para animar la grilla usá grilla_esferica.")
    resolucion = tuple(resolucion)
    n = validar_salida(resolucion, ss, animar, fps, segundos, save)
    escena = crear_fondo(fondo, textura, giro, fase, credito)
    es_cielo = isinstance(escena, Cielo)
    eventos = eventos_radiales(metrica, r0, r_max, r_stop, escena)
    x0, tetrada = construir_observador(metrica, r0)
    sensor = tuple(d * ss for d in resolucion)
    camara = construir_camara(x0, sensor, fov)

    parametros = ", ".join(f"{k}={v}" for k, v in metrica.params.items())
    titulo = f"Lensing · {fondo} · {clave.replace('_', ' ')} ({parametros})"
    print(titulo)
    print(f"Salida {resolucion}, sensor {sensor}, FOV {fov}°, r0={r0}, escape={eventos[-1].r_max}")
    inicio = time.perf_counter()
    if simetria:
        resultado = trazar_orbital(metrica, camara, tetrada, eventos=eventos, posiciones=not es_cielo)
        print(f"Rayos únicos = {resultado.rayos_unicos:,}")
    else:
        resultado = trazar_completo(metrica, camara, tetrada, eventos)
    print(f"Trazado = {time.perf_counter()-inicio:.3f} s")

    if es_cielo:
        generar = preparar_cuadros(escena, resultado, camara, ss, n)
        del escena
        if not devolver:
            del resultado  # La animación solo necesita el mapa UV.
        if animar and not devolver:
            cuadro = generar
        else:
            image = generar(0)
            cuadro = lambda i: image if i == 0 else generar(i)
    else:
        image = RayTracingRenderer(escena).render(resultado, camara, ss=ss)
        if not devolver:
            del resultado

    if save:
        sufijo = fondo if es_cielo else "grid"
        extension = "mp4" if animar else "png"
        destino = ROOT / "Plots" / "graficos" / f"lensing_{clave}_{sufijo}.{extension}"
        destino.parent.mkdir(parents=True, exist_ok=True)
        if animar:
            guardar_video(destino, cuadro, resolucion, fps, n, hilos=hilos_ffmpeg)
        else:
            plt.imsave(destino, image, origin="upper")
        print(f"Guardado: {destino}")

    elif show:
        mostrar_cuadros(cuadro if animar else lambda i: image, n, fps, titulo)

    if devolver:
        return (image / 255. if es_cielo else image), resultado


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lensing con cámara estática y radial.")
    parser.add_argument("metrica", nargs="?", choices=METRICAS, default=METRICA)
    parser.add_argument("--fondo", choices=FONDOS)
    parser.add_argument("--animar", action=argparse.BooleanOptionalAction, default=ANIMAR, help="Una vuelta completa a radio fijo")
    parser.add_argument("--textura", type=Path, help="Panorama equirectangular 2:1")
    parser.add_argument("--credito", help="Crédito para una textura propia")
    parser.add_argument("--resolucion", nargs=2, type=int, default=RESOLUCION, metavar=("ANCHO", "ALTO"))
    parser.add_argument("--radio", type=float, default=R0)
    parser.add_argument("--escape", type=float)
    parser.add_argument("--fov", type=float, default=FOV)
    parser.add_argument("--simetria", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ss", type=int, default=SS, help="Muestras por eje de cada píxel")
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--hilos-ffmpeg", type=int, default=HILOS_FFMPEG)
    parser.add_argument("--segundos", type=float, default=SEGUNDOS)
    parser.add_argument("--giro", type=float, help="Inclinación en grados")
    parser.add_argument("--fase", type=float, help="Longitud inicial en grados")
    parser.add_argument("--guardar", action="store_true", help="Guardar PNG o MP4 sin abrir una ventana")
    args = parser.parse_args()
    main(metrica=args.metrica, fondo=args.fondo, simetria=args.simetria,
         r0=args.radio, r_max=args.escape, fov=args.fov,
         animar=args.animar, textura=args.textura, credito=args.credito,
         resolucion=args.resolucion, ss=args.ss, fps=args.fps, segundos=args.segundos,
         giro=args.giro, fase=args.fase, save=args.guardar, devolver=False,
         hilos_ffmpeg=args.hilos_ffmpeg)
