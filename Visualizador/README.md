[RG](../README.md) / **Visualizador** · [Motor](../Solver/README.md) · [Embedding](../Plots/Embedding/README.md) · [Ray tracing](../Plots/RayTracing/README.md)

# De la trayectoria a la imagen

Una escena 3D muestra posiciones elegidas por quien dibuja. Una imagen de cámara reúne luz que llega a un observador. Esta diferencia se aprecia al comparar las partículas de abajo con el [disco de acreción de la portada](../Plots/RayTracing/README.md#disco-de-acreción). En la escena se puede seguir un punto por su órbita. En la imagen óptica, el mismo emisor puede aparecer en varias posiciones.

<p align="center">
  <img src="../Plots/graficos/portada/kerr_particulas.webp" alt="Vista oblicua de 1800 partículas alrededor de la malla del horizonte de Kerr">
</p>

> *Kerr, $`a=0.9`$. El giro de los meridianos marca la velocidad angular del horizonte $`\Omega_H=a/(2r_+)`$ para $`M=1`$. La malla sirve como referencia visual. El horizonte carece de marcas materiales.*

## Superficies y trayectorias

[`embedding.py`](embedding.py) implementa la construcción de [superficies de revolución](../Plots/Embedding/README.md#del-tensor-a-la-superficie). `surface` genera las matrices $`X,Y,Z`$ y almacena el perfil radial. `project` selecciona los puntos de la geodésica dentro del dominio e interpola el perfil para obtener sus posiciones en la superficie.

[`escena.py`](escena.py) organiza la figura de Matplotlib con `EscenaEmbedding`.

| Método | Trabajo que realiza |
| --- | --- |
| `build_surface()` | Construye la malla y la conserva para la siguiente llamada. |
| `add_geodesica(resultado, ...)` | Proyecta la trayectoria y guarda el parámetro de las muestras visibles. |
| `draw(...)` | Dibuja la superficie y las curvas completas. |
| `animate(...)` | Interpola las curvas sobre una secuencia temporal común y actualiza puntos y estelas. |

La interpolación usa PCHIP cuando hay al menos tres muestras y es lineal con dos. La animación general conserva la posición del extremo una vez que se acaba una trayectoria. Aumentar `frames` suaviza la reproducción. Para mejorar la precisión de la órbita hay que revisar las tolerancias o el paso del [integrador](../Solver/README.md).

## Órbitas fuera del plano ecuatorial

[`geodesicas_kerr.py`](../Plots/geodesicas_kerr.py) usa coordenadas cartesianas oblatas para mostrar la evolución de $`\theta`$ además de $`r`$ y $`\phi`$.

```math
\begin{aligned}
X &= \sqrt{r^2+a^2}\sin\theta\cos\phi,\\
Y &= \sqrt{r^2+a^2}\sin\theta\sin\phi,\\
Z &= r\cos\theta.
\end{aligned}
```

Es una representación de coordenadas. Las distancias euclídeas en esta vista no miden distancias propias. La ocultación se calcula en proyección ortográfica contra el esferoide central.

- `main` compara la órbita ecuatorial naranja con una inclinada celeste. Registra los cruces ascendentes del ecuador y calcula cuánto avanza el nodo en un ciclo polar. La estela se desvanece y su duración se expresa en esos ciclos.
- `disco` reutiliza un ciclo por anillo y distribuye las partículas en fase y azimut. Las trayectorias de caída y dispersión se reponen al llegar al corte. La cantidad de puntos dibujados puede superar ampliamente la de integraciones independientes.

La escena de arriba muestra 1792 partículas ligadas distribuidas en 24 anillos, seis en caída y dos en dispersión. Para reproducirla o comparar los planos orbitales, ejecutá desde la raíz una de las dos llamadas.

```python
from Plots import geodesicas_kerr as kerr

kerr.disco(a=0.9, cantidad=1800, apertura=7., frames=180, dt=0.65,
           ani=True, rotar=True, save=True, show=False)

# kerr.main(a=0.9, r=7., inclinacion=10., ciclos=6, estela=1.5, ani=True)
```

## De la cámara al cielo

La ruta óptica parte de un sensor y termina en un arreglo RGB. Las decisiones de encuadre, métrica y exposición están en [Plots/RayTracing](../Plots/RayTracing/README.md).

| Módulo | Función |
| --- | --- |
| [cam.py](RayTracing/cam.py) | `Camara` construye los ejes locales y una dirección unitaria por muestra. Recibe `(ancho, alto)` y una apertura vertical en radianes. Las funciones de los plots reciben grados. |
| [simetria.py](RayTracing/simetria.py) | Reduce el sensor a pendientes únicas en escenas esféricas y reconstruye las direcciones de escape en orden de píxel. |
| [render.py](RayTracing/render.py) | `RayTracingRenderer.escapes` unifica resultados del integrador general y del orbital. Para un fondo plano prolonga los escapes hasta el plano y promedia los subpíxeles. |
| [background.py](RayTracing/background.py) | Define la grilla plana y genera un panorama de meridianos y paralelos con el mismo estilo. |
| [cielo.py](RayTracing/cielo.py) | Convierte direcciones en longitudes y colatitudes, interpola el panorama, agrega los créditos y gestiona la reproducción y el video. |

En el sistema local ortonormal, una dirección unitaria $`\hat n`$ define el vector nulo $`k^{\hat\mu}=(-1,\hat n)`$. El signo temporal apunta al pasado. La [tétrada](../Tensores/operaciones.py) transforma ese vector a la base coordenada antes de integrar.

Para un cielo lejano basta guardar una dirección por escape. `Cielo` recibe un panorama equirectangular RGB de proporción 2 a 1. El muestreo bilineal conecta los extremos en longitud. Al animar la [vuelta de cámara](../Plots/RayTracing/README.md#una-vuelta-alrededor-de-schwarzschild), la fase cambia sin reconstruir el mapa.

## Exportación

Las escenas de Matplotlib se guardan mediante [`finalizar`](../Plots/Embedding/_common.py). Para el trazado de rayos, `guardar_video` envía los cuadros a FFmpeg a medida que se generan, con H.264 y dimensiones pares. `mostrar_cuadros` elige el índice según el tiempo transcurrido, por lo que una vista previa lenta puede saltar cuadros que sí se incluyen en el MP4.
