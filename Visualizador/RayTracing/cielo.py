"""Proyección esférica y reproducción de una vuelta a radio fijo."""

from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit, prange
from PIL import Image, ImageDraw, ImageFont

from Solver.ray_tracing import STATUS_ESCAPE, STATUS_HORIZON
from Visualizador.RayTracing.render import RayTracingRenderer


def coordenadas_cielo(status, direccion, forma, giro=0.0):
    """Convierte las direcciones de escape en coordenadas normalizadas del panorama.

    U recorre una vuelta en longitud y V la colatitud dividida por pi. Una U
    negativa marca captura. En la base de lensing, el centro apunta hacia -X,
    la derecha hacia +Z y las filas crecen hacia +Y. giro se mide en radianes.
    """
    c, s = np.cos(giro), np.sin(giro)
    if not np.isin(status, (STATUS_ESCAPE, STATUS_HORIZON)).all():
        raise ValueError("Hay rayos sin resolver o eventos incompatibles con el cielo.")
    uv = np.full((status.size, 2), -1., dtype=np.float32)
    inicio = 0
    for i in range(0, status.size, 262144):  # Limita los temporales del sobremuestreo.
        bloque = uv[i:i+262144]
        escape = status[i:i+len(bloque)] == STATUS_ESCAPE
        fin = inicio + np.count_nonzero(escape)
        x, y, z = direccion[inicio:fin].T
        derecha = c*z + s*y
        norte = s*z - c*y
        longitud = np.arctan2(derecha, -x)
        longitud[(x == 0) & (derecha == 0)] = 0.
        bloque[escape, 0] = 0.5 + longitud/(2*np.pi)
        bloque[escape, 1] = np.arccos(np.clip(norte, -1., 1.))/np.pi
        inicio = fin
    return uv.reshape(*forma, 2)


@njit(parallel=True, cache=True)
def muestrear_cielo(textura, uv, vueltas, ss):
    """Filtrado bilineal periódico en longitud y promedio de ss² subpíxeles."""
    h, w = textura.shape[:2]
    alto, ancho = uv.shape[0]//ss, uv.shape[1]//ss
    rgb = np.empty((alto, ancho, 3), np.uint8)
    desplazamiento = (vueltas % 1.)*w - 0.5
    for i in prange(alto):
        for j in range(ancho):
            rojo, verde, azul = 0., 0., 0.
            for di in range(ss):
                for dj in range(ss):
                    u, v = uv[i*ss+di, j*ss+dj]
                    if u < 0.:
                        continue
                    x = u*w + desplazamiento
                    y = min(max(v*h-0.5, 0.), h-1.)
                    ix, iy = int(np.floor(x)), int(y)
                    a, b = x-ix, y-iy
                    ix = ix % w
                    ix1, iy1 = (ix+1) % w, min(iy+1, h-1)
                    for k in range(3):
                        arriba = (1.-a)*textura[iy, ix, k] + a*textura[iy, ix1, k]
                        abajo = (1.-a)*textura[iy1, ix, k] + a*textura[iy1, ix1, k]
                        valor = (1.-b)*arriba + b*abajo
                        if k == 0:
                            rojo += valor
                        elif k == 1:
                            verde += valor
                        else:
                            azul += valor
            rgb[i, j, 0] = int(rojo/(ss*ss)+0.5)
            rgb[i, j, 1] = int(verde/(ss*ss)+0.5)
            rgb[i, j, 2] = int(azul/(ss*ss)+0.5)
    return rgb


class Cielo:
    """Panorama cilíndrico equidistante 2:1 con giro y fase en grados."""

    def __init__(self, textura, *, giro=24., fase=0., credito=None):
        """Carga una textura RGB de ocho bits y determina el crédito de los fondos incluidos."""
        if isinstance(textura, np.ndarray):
            self.textura = textura
        else:
            ruta = Path(textura)
            with Image.open(ruta) as im:
                self.textura = np.array(im.convert("RGB"))
            if ruta.stem.lower() == "eso0932a":
                credito = "Cielo: ESO/S. Brunier"  # https://www.eso.org/public/images/eso0932a/ · CC BY 4.0
            elif ruta.stem.lower() in ("starmap_2020_4k", "hiptyc_2020_4k"):
                credito = "NASA SVS / Ernie Wright"
        if (self.textura.ndim != 3 or self.textura.shape[2] != 3
                or self.textura.dtype != np.uint8 or not self.textura.size
                or self.textura.shape[1] != 2*self.textura.shape[0]):
            raise ValueError("Usá un panorama RGB de 8 bits equirectangular 2:1 de 360° × 180°.")
        if not np.isfinite([giro, fase]).all():
            raise ValueError("El giro y la fase deben ser finitos.")
        self.giro = np.radians(giro)
        self.fase = fase/360.
        self.credito = credito

    def proyectar(self, status, direccion, forma):
        """Asocia los escapes con sus píxeles y construye el mapa de coordenadas del cielo."""
        return coordenadas_cielo(status, direccion, forma, self.giro)

    def cuadros(self, uv, *, ss=1, n=1):
        """Devuelve un generador de n cuadros para una vuelta completa a partir del mapa uv.

        Con n = 1 se usa la textura sin filtrado temporal. ss indica el número de
        muestras por eje que se promedian para obtener cada píxel.
        """
        from scipy.ndimage import uniform_filter1d
        if ss < 1 or n < 1 or uv.shape[0] % ss or uv.shape[1] % ss:
            raise ValueError("Revisá el número de cuadros y el sobremuestreo.")
        cielo = self.textura
        if n > 1:
            ventana = 2*round(cielo.shape[1]/(4*n))+1
            if ventana > 1:
                cielo = uniform_filter1d(cielo, ventana, axis=1, mode="wrap")
        fase = self.fase

        def cuadro(i):
            """Desplaza la longitud según la fase del cuadro y muestrea el panorama."""
            return muestrear_cielo(cielo, uv, fase + (i % n)/n, ss)

        return cuadro


## Créditos y composición

def rotulo(resolucion, texto):
    """Prepara una función que coloca el crédito sobre la imagen ya proyectada."""
    from matplotlib.font_manager import findfont
    if not texto:
        return lambda rgb: rgb
    w, h = resolucion
    lado = min(w, h)
    archivo = findfont("DejaVu Sans")
    fuente = ImageFont.truetype(archivo, max(11, lado//60))
    if fuente.getlength(texto) + 6 > w:
        fuente = ImageFont.truetype(archivo, max(5, int(fuente.size*(w-6)/fuente.getlength(texto))))
    ancho = int(fuente.getlength(texto))+6
    alto = fuente.size+8
    if ancho > w or alto > h:
        raise ValueError("Aumentá la resolución para que entre el crédito.")
    capa = Image.new("RGBA", (ancho, alto))
    ImageDraw.Draw(capa).text((3, 2), texto, font=fuente, fill=(255, 255, 255, 225),
                               stroke_width=1, stroke_fill=(0, 0, 0, 190))
    rgba = np.asarray(capa)
    alfa = rgba[:, :, 3:]/255.

    def aplicar(rgb):
        """Mezcla el rótulo con la esquina inferior izquierda del arreglo RGB recibido."""
        margen = min(lado//50, w-ancho, h-alto)
        y = h-alto-margen
        bloque = rgb[y:y+alto, margen:margen+ancho]
        bloque[:] = bloque*(1-alfa) + rgba[:, :, :3]*alfa
        return rgb
    return aplicar


def preparar_cuadros(cielo, resultado, camara, ss, n):
    """Calcula el mapa angular una vez y devuelve un generador de cuadros con crédito."""
    _, direccion = RayTracingRenderer.escapes(resultado, posiciones=False)
    uv = cielo.proyectar(resultado.status, direccion, camara.shape)
    resolucion = (camara.width//ss, camara.height//ss)
    firmar = rotulo(resolucion, cielo.credito)
    generar = cielo.cuadros(uv, ss=ss, n=n)
    return lambda i: firmar(generar(i))


## Exportación y vista previa

def guardar_video(destino, cuadro, resolucion, fps, n, *, hilos=2):
    """Envía n cuadros RGB a FFmpeg a medida que se generan para escribir un MP4.

    La resolución se expresa como (ancho, alto). hilos controla el codificador H.264.
    """
    import imageio_ffmpeg as ffmpeg
    if any(x % 2 for x in resolucion):
        raise ValueError("El MP4 requiere ancho y alto pares.")
    if type(hilos) is not int or hilos < 1:
        raise ValueError("La cantidad de hilos de FFmpeg debe ser un entero positivo.")
    flujo = ffmpeg.write_frames(
        str(destino), resolucion, fps=fps, codec="libx264",
        pix_fmt_out="yuv420p", macro_block_size=1, quality=None,
        output_params=["-threads", str(hilos), "-filter_threads", "1",
                       "-crf", "16", "-preset", "fast", "-movflags", "+faststart"],
    )
    flujo.send(None)
    inicio = ultimo = perf_counter()
    print(f"MP4 [{' ' * 24}] 0/{n}", end="", flush=True)
    try:
        for i in range(n):
            flujo.send(cuadro(i))
            hechos = i + 1
            ahora = perf_counter()
            if hechos == n or ahora - ultimo >= 0.5:
                ultimo = ahora
                tasa = hechos / max(ahora - inicio, 1e-9)
                minutos, segundos = divmod(round((n - hechos) / tasa), 60)
                barra = "#" * (24 * hechos // n)
                print(f"\rMP4 [{barra:24}] {hechos}/{n}  {hechos/n:5.1%}  "
                      f"{tasa:5.1f} fps  Restan {minutos:02d}:{segundos:02d}  ",
                      end="", flush=True)
    finally:
        print("\nCerrando MP4...", flush=True)
        flujo.close()


def mostrar_cuadros(cuadro, n, fps, titulo):
    """Reproduce la secuencia en una ventana respetando la duración fijada por n y fps."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.canvas.manager.set_window_title(titulo)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_axis_off()
    imagen = ax.imshow(cuadro(0), interpolation="hanning")
    if n > 1:
        inicio = perf_counter()

        def actualizar(_):
            """Elige el cuadro por tiempo transcurrido para compensar demoras de dibujo."""
            imagen.set_data(cuadro(int((perf_counter()-inicio)*fps) % n))
            return (imagen,)
        fig.animacion = FuncAnimation(fig, actualizar, interval=1000/fps,
                                      blit=True, cache_frame_data=False)
    plt.show()
