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
    """Con espesor cero se reutiliza la caché ecuatorial. El borde va por separado."""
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


def _flujo(a, r_out):
    """Flujo relativo de Page–Thorne, M=1, torque nulo en el ISCO."""
    r = np.geomspace(isco(a), r_out, 4096)
    omega = 1/(r**1.5+a)
    raiz = np.sqrt(1-3/r+2*a/r**1.5)
    # D = E - Omega L = 1/u^t
    D = raiz/(1+a/r**1.5)
    L = np.sqrt(r)*(1-2*a/r**1.5+(a/r)**2)/raiz
    integral = np.r_[0., np.cumsum(.5*(D[:-1]+D[1:])*np.diff(L))]
    f = 1.5*np.sqrt(r)*omega**2*integral/(r*D**2)
    return r, np.maximum(f, 0.)/f.max()


def _textura(semilla=27):
    """Campo periódico en log(r) y azimut, con estructura a varias escalas."""
    rng = np.random.default_rng(semilla)
    h, w = 512, 1024
    kr = 2*np.pi*fftfreq(h)[:, None]
    kp = 2*np.pi*rfftfreq(w)[None, :]
    # Más correlación en azimut. Suavizar el detalle más fino que la malla.
    filtro = (1 + (8*kr)**2 + (30*kp)**2)**(-.8)
    filtro *= np.exp(-.5*((.85*kr)**2 + (3*kp)**2))
    campo = irfft2(rfft2(rng.standard_normal((h, w)))*filtro)
    campo = (campo-campo.mean())/campo.std()
    # Cada instante de referencia usa otro sector del mismo campo periódico.
    offsets = rng.integers(0, (h, w), size=(16, 2048, 2), dtype=np.int32)
    return campo.astype(np.float32), offsets


def _paleta():
    """Tres muestras de Planck con temperatura de visualización y blanco de referencia."""
    u = np.arange(8192)/8192.
    luz = u/(1-u)
    # Escala elegida para visualización. La masa y tasa de acreción no están fijadas.
    T = np.maximum(500., 5100*luz**.25)
    x = 1.4387769e7/np.array([650., 550., 450.])
    rgb = np.expm1(x/6500.)/np.expm1(x[None, :]/T[:, None])
    rgb /= rgb.max(axis=1, keepdims=True)
    rgb *= (2.4*luz)[:, None]
    return (rgb/(1+rgb)).astype(np.float32)


@njit(inline="always")
def _muestrear(ruido, u, v):
    """Interpolación bilineal periódica, equivalente a order=1, mode='grid-wrap'."""
    h, w = ruido.shape
    i, j = int(np.floor(u)), int(np.floor(v))
    x, y = u-i, v-j
    # Las dimensiones del campo son potencias de dos.
    i, j = i & (h-1), j & (w-1)
    i1, j1 = (i+1) & (h-1), (j+1) & (w-1)
    a = ruido[i, j]*(1-y) + ruido[i, j1]*y
    b = ruido[i1, j]*(1-y) + ruido[i1, j1]*y
    return a*(1-x) + b*x


@njit(inline="always")
def _banda(ruido, offsets, nivel, tiempo, avance, u, v):
    """Transportar dos patrones desde sus instantes de referencia hasta la emisión."""
    s = tiempo + .61803398875*nivel
    n = int(np.floor(s))
    x = s-n
    fila = nivel & (offsets.shape[0]-1)
    i = n & (offsets.shape[1]-1)
    j = (n+1) & (offsets.shape[1]-1)
    p = v - avance*x
    a = _muestrear(ruido, u+offsets[fila, i, 0], p+offsets[fila, i, 1])
    b = _muestrear(ruido, u+offsets[fila, j, 0], p+avance+offsets[fila, j, 1])
    # Interpolación suave que conserva la varianza para patrones independientes.
    q = x*x*(3-2*x)
    return ((1-q)*a+q*b)/np.sqrt((1-q)**2+q*q)


@njit(inline="always")
def _turbulencia(ruido, offsets, t_em, omega, u, v, nivel, peso, vida):
    # Tiempos fijos por banda. Al mezclar las dos vecinas evitamos costuras
    # radiales y que el patrón se enrolle indefinidamente al avanzar el video.
    # Factor calibrado para que la correlación caiga a ~1/e en vida órbitas.
    paso = 1.14*vida*(1 << nivel)
    avance = omega*paso*ruido.shape[1]/(2*np.pi)
    x = t_em/paso
    a = _banda(ruido, offsets, nivel, x, avance, u, v)
    b = _banda(ruido, offsets, nivel+1, .5*x, 2*avance, u, v)
    return ((1-peso)*a+peso*b)/np.sqrt((1-peso)**2+peso*peso)


@njit(parallel=True, cache=True)
def _colores(destino, indices, t_obs, ruido, offsets, paleta, vida, contraste,
             brillo, fase, omega, radial, opacidad, t, nivel, peso):
    for j in prange(len(indices)):
        i = indices[j]
        v = fase[j]*ruido.shape[1]/(2*np.pi)
        f = _turbulencia(ruido, offsets, t_obs+t[j], omega[j], radial[j], v, nivel[j], peso[j], vida)
        densidad = np.exp(contraste*f-.5*contraste**2)
        luz = brillo[j]*densidad
        k = min(len(paleta)-1, int(len(paleta)*luz/(1+luz)))
        # En el borde, las fluctuaciones advectadas también modulan la transmisión.
        alfa = opacidad[j]
        alfa = alfa*densidad/(1-alfa+alfa*densidad)
        for canal in range(3):
            fondo = destino[i, canal]/255.
            lineal = alfa*paleta[k, canal] + (1-alfa)*fondo*fondo
            destino[i, canal] = np.rint(255*np.sqrt(lineal))


def _campos(impactos, a, flujo, r_out, ancho, exposicion):
    t, r, phi, g = impactos.T
    omega = 1/(r**1.5+a)
    brillo = exposicion*np.interp(r, *flujo)*g**4
    log_r = np.log(r/isco(a))
    radial = 180*log_r
    fase = phi + 2.6*log_r
    # Bandas de períodos orbitales en unidades M, espaciadas por factores de dos.
    escala = np.log2(2*np.pi/omega)
    nivel = np.floor(escala).astype(np.int32)
    peso = escala-nivel
    # Transición exterior fenomenológica con primera y segunda derivada nulas.
    q = np.clip((r_out-r)/ancho, 0., 1.)
    opacidad = q**3*(10+q*(6*q-15))
    campos = tuple(x.astype(np.float32, copy=False) for x in (brillo, fase, omega, radial, opacidad))
    return (*campos, np.ascontiguousarray(t, dtype=np.float32), nivel, peso.astype(np.float32))


def preparar_cuadros(a, inclinacion, resolucion, radio, fov, r_out, fondo, cache, borde, exposicion, exposicion_cielo, espesor, vida=.30, contraste=.48, semilla=27):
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

    # Componer desde atrás. En una segunda intersección se conserva su propio retardo.
    cielo = (~disco) & np.any(datos[:, :3] != 0, axis=1)
    secundario = atras[:, 3] > 0
    escapes = (~secundario) & np.any(atras[:, :3] != 0, axis=1)
    cielo[exterior] = escapes
    direccion = datos[cielo, :3]
    if escapes.any():
        # Sustituir solo las direcciones de fondo detrás de la franja translúcida.
        pos = np.searchsorted(np.flatnonzero(cielo), exterior[escapes])
        direccion[pos] = atras[escapes, :3]
    rgb, firmar = preparar_fondo(fondo, resolucion, cielo, direccion)
    del direccion
    if exposicion_cielo != 1.:
        curva = np.rint(np.clip(np.arange(256)*np.sqrt(exposicion_cielo), 0, 255)).astype(np.uint8)
        rgb = curva[rgb]

    flujo = _flujo(a, r_out)
    capas = []
    if secundario.any():
        campos = _campos(atras[secundario], a, flujo, r_out, ancho, exposicion)
        capas.append((exterior[secundario], campos))
    del atras
    campos = _campos(datos[indices], a, flujo, r_out, ancho, exposicion)
    capas.append((indices, campos))
    del datos
    ruido, offsets = _textura(semilla)
    paleta = _paleta()

    def cuadro(t_obs):
        imagen = rgb.copy()
        for pixeles, campos in capas:
            _colores(imagen.reshape(-1, 3), pixeles, t_obs, ruido, offsets, paleta, vida, contraste, *campos)
        return firmar(imagen)

    return cuadro


def main(a=0.9, inclinacion=77., resolucion=(480, 270), radio=35., fov=33., r_out=16., fondo="cielo", fps=30, segundos=6., 
         velocidad=10., ani=True, save=False, show=True, cache=True, borde=.35, exposicion=1., exposicion_cielo=.6, espesor=.06,
         vida=.30, contraste=.48, semilla=27):
    """espesor es el máximo H/r de la fotosfera. Para el plano original usá 0.
    vida aproxima el tiempo de decorrelación en órbitas locales.
    contraste controla la dispersión logarítmica. Con 0 se ve el flujo liso.
    semilla determina el patrón inicial y su evolución.
    """
    
    if not -1 < a < 1 or not isco(a) < r_out < radio:
        raise ValueError("Revisá el spin, el radio exterior y la posición de la cámara.")
    n = round(fps*segundos) if ani else 1
    if ani and (n < 2 or fps <= 0 or (save and any(d % 2 for d in resolucion))):
        raise ValueError("Revisá los fps, la duración y las dimensiones pares del MP4.")

    generar = preparar_cuadros(a, inclinacion, resolucion, radio, fov, r_out, fondo, cache, borde, exposicion, exposicion_cielo, espesor, vida, contraste, semilla)

    def cuadro(i):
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
