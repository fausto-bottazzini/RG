"""Disco de acreción en Kerr visto por una cámara estática.

El trazado proporciona impactos, tiempos de emisión y corrimientos de frecuencia.
La textura, la paleta y la transparencia exterior modelan la apariencia del gas.
"""

from pathlib import Path
from warnings import warn
from hashlib import sha256
from tempfile import NamedTemporaryFile
from time import perf_counter
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from PIL import Image
from scipy.fft import fftfreq, rfftfreq, rfft2, irfft2
from numba import njit, prange

import config

from Plots.RayTracing._kerr import SALIDA, preparar_fondo
from Solver.kerr import mapa_disco
from Visualizador.RayTracing.cielo import guardar_video, mostrar_cuadros
from Plots.geodesicas_kerr import isco


def obtener_mapa(a, inclinacion, resolucion, radio, fov, r_out, cache, segundo=None, *, espesor=0.):
    """Calcula o recupera los impactos y las direcciones de fondo de una cámara.

    segundo selecciona los píxeles donde se busca un cruce posterior. La caché
    distingue la geometría de la fotosfera de los parámetros de color.
    """
    r_in = isco(a)
    carpeta = Path(__file__).resolve().parents[2] / config.CACHE_DIR / "kerr_disco"
    clave = ("v1", float(a), float(inclinacion), tuple(resolucion), float(radio), float(fov), float(r_in), float(r_out), 1000.)
    if espesor != 0.:
        clave += ("fotosfera-v1", float(espesor))
    if not 0 <= espesor <= 0.3:
        raise ValueError("El espesor debe estar entre 0 y 0.3.")
    if segundo is not None:
        clave += ("borde", sha256(segundo).hexdigest())
    ruta = carpeta / (sha256(repr(clave).encode()).hexdigest()[:24] + ".npy")
    if cache and ruta.is_file():
        try:
            return np.load(ruta, allow_pickle=False, mmap_mode="r")
        except (OSError, ValueError, EOFError) as exc:
            warn(f"No se pudo leer {ruta}. Se recalcula el mapa. {exc}")

    mapa = mapa_disco(a, inclinacion, resolucion, radio=radio, fov=fov, r_in=r_in, r_out=r_out, segundo_cruce=segundo, espesor=espesor)
    if cache:
        try:
            carpeta.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=carpeta, suffix=".tmp", delete=False) as temporal:
                tmp = Path(temporal.name)
            try:
                with tmp.open("wb") as destino:
                    np.save(destino, mapa, allow_pickle=False)
                tmp.replace(ruta)
            finally:
                tmp.unlink(missing_ok=True)
        except OSError as exc:
            warn(f"No se pudo guardar {ruta}. Se usa el mapa en memoria. {exc}")
    return mapa


## Perfil de emisión y textura

def _flujo(a, r_out):
    """Tabula el flujo relativo de Page–Thorne para M = 1 y torque nulo en el ISCO."""
    r = np.geomspace(isco(a), r_out, 4096)
    omega = 1/(r**1.5+a)
    raiz = np.sqrt(1-3/r+2*a/r**1.5)
    D = raiz/(1+a/r**1.5)  # D = E - ΩL = 1/u^t.
    L = np.sqrt(r)*(1-2*a/r**1.5+(a/r)**2)/raiz
    integral = np.r_[0., np.cumsum(.5*(D[:-1]+D[1:])*np.diff(L))]
    f = 1.5*np.sqrt(r)*omega**2*integral/(r*D**2)
    return r, np.maximum(f, 0.)/f.max()


def _textura(semilla=27):
    """Genera ruido periódico en log(r) y azimut con correlaciones a varias escalas."""
    rng = np.random.default_rng(semilla)
    h, w = 512, 1024
    kr = 2*np.pi*fftfreq(h)[:, None]
    kp = 2*np.pi*rfftfreq(w)[None, :]
    filtro = (1 + (8*kr)**2 + (30*kp)**2)**(-.8)  # Mayor correlación en azimut.
    filtro *= np.exp(-.5*((.85*kr)**2 + (3*kp)**2))
    campo = irfft2(rfft2(rng.standard_normal((h, w)))*filtro)
    campo = (campo-campo.mean())/campo.std()
    offsets = rng.integers(0, (h, w), size=(16, 2048, 2), dtype=np.int32)  # Un sector distinto por instante.
    return campo.astype(np.float32), offsets


def _paleta():
    """Construye una paleta RGB con tres muestras de Planck y una escala térmica visual."""
    u = np.arange(8192)/8192.
    luz = u/(1-u)
    T = np.maximum(500., 5100*luz**.25)  # Escala visual sin fijar masa ni tasa de acreción.
    x = 1.4387769e7/np.array([650., 550., 450.])
    rgb = np.expm1(x/6500.)/np.expm1(x[None, :]/T[:, None])
    rgb /= rgb.max(axis=1, keepdims=True)
    rgb *= (2.4*luz)[:, None]
    return (rgb/(1+rgb)).astype(np.float32)


## Muestreo y evolución de la textura

@njit(inline="always")
def _muestrear(ruido, u, v):
    """Interpola cuatro vecinos y envuelve los índices en ambos ejes de la textura."""
    h, w = ruido.shape
    i, j = int(np.floor(u)), int(np.floor(v))
    x, y = u-i, v-j
    i, j = i & (h-1), j & (w-1)  # Las dimensiones son potencias de dos.
    i1, j1 = (i+1) & (h-1), (j+1) & (w-1)
    a = ruido[i, j]*(1-y) + ruido[i, j1]*y
    b = ruido[i1, j]*(1-y) + ruido[i1, j1]*y
    return a*(1-x) + b*x


@njit(inline="always")
def _banda(ruido, offsets, nivel, tiempo, avance, u, v):
    """Transporta dos patrones al tiempo de emisión y mezcla sus contribuciones."""
    s = tiempo + .61803398875*nivel
    n = int(np.floor(s))
    x = s-n
    fila = nivel & (offsets.shape[0]-1)
    i = n & (offsets.shape[1]-1)
    j = (n+1) & (offsets.shape[1]-1)
    p = v - avance*x
    a = _muestrear(ruido, u+offsets[fila, i, 0], p+offsets[fila, i, 1])
    b = _muestrear(ruido, u+offsets[fila, j, 0], p+avance+offsets[fila, j, 1])
    q = x*x*(3-2*x)  # La mezcla se normaliza para conservar la varianza.
    return ((1-q)*a+q*b)/np.sqrt((1-q)**2+q*q)


@njit(inline="always")
def _turbulencia(ruido, offsets, t_em, omega, u, v, nivel, peso, vida):
    """Interpola entre bandas de período orbital para evitar costuras radiales.

    La renovación de los patrones limita el enrollamiento por rotación diferencial.
    vida controla el tiempo de decorrelación en órbitas locales.
    """
    paso = 1.14*vida*(1 << nivel)  # Factor calibrado a 1/e tras el tiempo de vida.
    avance = omega*paso*ruido.shape[1]/(2*np.pi)
    x = t_em/paso
    a = _banda(ruido, offsets, nivel, x, avance, u, v)
    b = _banda(ruido, offsets, nivel+1, .5*x, 2*avance, u, v)
    return ((1-peso)*a+peso*b)/np.sqrt((1-peso)**2+peso*peso)


@njit(parallel=True, cache=True)
def _colores(destino, indices, t_obs, ruido, offsets, paleta, vida, contraste,
             brillo, fase, omega, radial, opacidad, t, nivel, peso):
    """Compone en destino la emisión y la transmisión de los píxeles de una capa.

    Cada impacto tiene su propio retardo. La textura se evalúa en el instante
    de emisión y la mezcla con el fondo se aproxima en intensidad lineal.
    """
    for j in prange(len(indices)):
        i = indices[j]
        v = fase[j]*ruido.shape[1]/(2*np.pi)
        f = _turbulencia(ruido, offsets, t_obs+t[j], omega[j], radial[j], v, nivel[j], peso[j], vida)
        densidad = np.exp(contraste*f-.5*contraste**2)
        luz = brillo[j]*densidad
        k = min(len(paleta)-1, int(len(paleta)*luz/(1+luz)))
        alfa = opacidad[j]  # La densidad también modula la transmisión del borde.
        alfa = alfa*densidad/(1-alfa+alfa*densidad)
        for canal in range(3):
            fondo = destino[i, canal]/255.
            lineal = alfa*paleta[k, canal] + (1-alfa)*fondo*fondo
            destino[i, canal] = np.rint(255*np.sqrt(lineal))


## Composición de los cuadros

def _campos(impactos, a, flujo, r_out, ancho, exposicion):
    """Precalcula brillo, fase, rotación, opacidad y tiempos a partir de los impactos.

    El brillo bolométrico incorpora el factor g⁴. Las bandas temporales y la
    transparencia del borde son parte del modelo visual.
    """
    t, r, phi, g = impactos.T
    omega = 1/(r**1.5+a)
    brillo = exposicion*np.interp(r, *flujo)*g**4  # La intensidad bolométrica escala como g⁴.
    log_r = np.log(r/isco(a))
    radial = 180*log_r
    fase = phi + 2.6*log_r
    escala = np.log2(2*np.pi/omega)  # Los períodos de bandas vecinas difieren por un factor dos.
    nivel = np.floor(escala).astype(np.int32)
    peso = escala-nivel
    q = np.clip((r_out-r)/ancho, 0., 1.)
    opacidad = q**3*(10+q*(6*q-15))  # La transición anula las dos primeras derivadas en los extremos.
    campos = tuple(x.astype(np.float32, copy=False) for x in (brillo, fase, omega, radial, opacidad))
    return (*campos, np.ascontiguousarray(t, dtype=np.float32), nivel, peso.astype(np.float32))


def preparar_cuadros(a, inclinacion, resolucion, radio, fov, r_out, fondo, cache, borde, exposicion, exposicion_cielo, espesor, vida=.30, contraste=.48, semilla=27):
    """Devuelve un generador de imágenes RGB que reutiliza los mapas y el fondo.

    Solo se busca qué hay detrás del disco en la franja exterior translúcida.
    Las capas se componen desde la más lejana, cada una con su propio retardo.
    """
    if not np.isfinite(vida) or vida <= 0 or not 0 <= contraste <= 2:
        raise ValueError("Usá vida positiva y contraste entre 0 y 2.")
    if not 0 < borde <= 1 or exposicion <= 0 or exposicion_cielo < 0:
        raise ValueError("Revisá el ancho relativo del borde y las exposiciones.")
    inicio = perf_counter()
    args = a, inclinacion, resolucion, radio, fov, r_out, cache
    datos = obtener_mapa(*args, espesor=espesor).reshape(-1, 4)
    disco = datos[:, 3] > 0
    indices = np.flatnonzero(disco)
    if not indices.size:
        raise ValueError("Ningún rayo alcanzó el disco.")
    ancho = borde*(r_out-isco(a))
    exterior = np.flatnonzero(disco & (datos[:, 1] > r_out-ancho))
    atras = obtener_mapa(*args, segundo=exterior, espesor=espesor) if exterior.size else np.empty((0, 4))
    print(f"Mapas del disco y del borde en {perf_counter()-inicio:.3f} s")

    cielo = (~disco) & np.any(datos[:, :3] != 0, axis=1)
    secundario = atras[:, 3] > 0
    escapes = (~secundario) & np.any(atras[:, :3] != 0, axis=1)
    cielo[exterior] = escapes
    direccion = datos[cielo, :3]
    if escapes.any():
        pos = np.searchsorted(np.flatnonzero(cielo), exterior[escapes])
        direccion[pos] = atras[escapes, :3]  # Solo cambia el cielo detrás del borde.
    rgb, firmar = preparar_fondo(fondo, resolucion, cielo, direccion)
    del direccion
    if exposicion_cielo != 1.:
        curva = np.rint(np.clip(np.arange(256)*np.sqrt(exposicion_cielo), 0, 255)).astype(np.uint8)
        rgb = curva[rgb]

    flujo = _flujo(a, r_out)
    capas = []
    if secundario.any():  # Cada capa conserva su propio retardo de emisión.
        campos = _campos(atras[secundario], a, flujo, r_out, ancho, exposicion)
        capas.append((exterior[secundario], campos))
    del atras
    campos = _campos(datos[indices], a, flujo, r_out, ancho, exposicion)
    capas.append((indices, campos))
    del datos
    ruido, offsets = _textura(semilla)
    paleta = _paleta()

    def cuadro(t_obs):
        """Genera la imagen en el tiempo de observación t_obs sin alterar el fondo compartido."""
        imagen = rgb.copy()
        for pixeles, campos in capas:
            _colores(imagen.reshape(-1, 3), pixeles, t_obs, ruido, offsets, paleta, vida, contraste, *campos)
        return firmar(imagen)

    return cuadro


def main(a=0.9, inclinacion=77., resolucion=(480, 270), radio=35., fov=33., r_out=16., fondo="cielo", fps=30, segundos=6., 
         velocidad=10., ani=True, save=False, show=True, cache=True, borde=.35, exposicion=1., exposicion_cielo=.6, espesor=.06,
         vida=.30, contraste=.48, semilla=27):
    """Renderiza una imagen o una animación del disco de Kerr en unidades M = 1.

    Parámetros
    ----------
    a : float
        Giro del agujero negro, con -1 < a < 1.
    inclinacion, fov : float
        Ángulo desde el eje de giro y campo visual vertical, en grados.
    resolucion : tuple
        Ancho y alto de salida. El MP4 requiere dimensiones pares.
    radio, r_out : float
        Radios de la cámara y del borde exterior. El borde interior es el ISCO.
    fondo : str
        Panorama o grilla esférica detrás del disco.
    fps, segundos, velocidad : float
        Cadencia y duración del video. velocidad mide el avance de tiempo
        coordenado por segundo de reproducción.
    ani, save, show, cache : bool
        Activan la animación, la exportación, la vista previa y la caché de mapas.
        Al guardar se omite la vista previa.
    borde, espesor : float
        Fracción radial translúcida y máximo H/r de la fotosfera. Con espesor
        cero se recupera el disco ecuatorial.
    exposicion, exposicion_cielo : float
        Escalas de brillo del disco y del panorama.
    vida, contraste : float
        Tiempo de decorrelación en órbitas locales y dispersión logarítmica de
        la textura. Con contraste cero se ve el flujo liso.
    semilla : int
        Fija la realización del ruido y su evolución.
    """
    
    if not -1 < a < 1 or not isco(a) < r_out < radio:
        raise ValueError("Revisá el spin, el radio exterior y la posición de la cámara.")
    n = round(fps*segundos) if ani else 1
    if ani and (n < 2 or fps <= 0 or (save and any(d % 2 for d in resolucion))):
        raise ValueError("Revisá los fps, la duración y las dimensiones pares del MP4.")

    generar = preparar_cuadros(a, inclinacion, resolucion, radio, fov, r_out, fondo, cache, borde, exposicion, exposicion_cielo, espesor, vida, contraste, semilla)

    def cuadro(i):
        """Convierte el índice de cuadro a tiempo coordenado según velocidad y fps."""
        return generar(velocidad*i/fps if ani else 0.)

    if save:
        SALIDA.mkdir(parents=True, exist_ok=True)
        if ani:
            guardar_video(SALIDA / "kerr_disco.mp4", cuadro, resolucion, fps, n, hilos=2)
        else:
            Image.fromarray(cuadro(0)).save(SALIDA / "kerr_disco.png")
    elif show:
        mostrar_cuadros(cuadro, n, fps, "Kerr")


if __name__ == "__main__":
    main(a=0.8, inclinacion=77., resolucion=(1920, 1080), radio=35., fov=37., r_out=16., fondo="estrellas", espesor=0.06,
         vida=.30, contraste=.48, semilla=27, fps=30, segundos=6., velocidad=10., ani=True, save=False)
