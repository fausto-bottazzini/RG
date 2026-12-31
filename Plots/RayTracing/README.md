[RG](../../README.md) / **Ray tracing** · [Motor](../../Solver/README.md) · [Cámara y fondos](../../Visualizador/README.md) · [Créditos del cielo](fondos/README.md)

# Lentes gravitacionales y discos de acreción

¿Qué parte del cielo termina en cada píxel? El trazador parte de la cámara y sigue geodésicas nulas hacia el pasado. Si el rayo escapa se consulta el fondo. Si termina en el corte interior se pinta de negro. Si encuentra material emisor, se calcula la luz que llega desde ese punto.

## Una vuelta alrededor de Schwarzschild

<p align="center">
  <a href="../graficos/raytracing/schwarzschild_orbita.mp4"><img src="../graficos/raytracing/schwarzschild_orbita.webp" alt="Cielo de la Vía Láctea desviado por Schwarzschild junto a un plano de la órbita con la posición y la apertura de la cámara"></a>
</p>

> *El punto celeste recorre una órbita de radio 35 M en 48 segundos. Las dos líneas muestran el campo visual de 57°. El círculo blanco representa el horizonte. Su radio de 2 M está a escala con la órbita de la cámara.*
>
> [Ver el MP4](../graficos/raytracing/schwarzschild_orbita.mp4) · Cielo de [ESO/S. Brunier](fondos/README.md), reproyectado por RG.

### El radio de Einstein

Seguí una región brillante de la Vía Láctea cuando pasa por detrás del agujero negro. Su imagen se estira en forma de arco. Si una fuente puntual lejana se alineara exactamente con el centro de la lente y el observador, recibiríamos luz de esa fuente desde todas las direcciones de una circunferencia. El radio angular de ese anillo es el **radio de Einstein**.

En esta cámara, el anillo primario se encuentra a **21,75°** del centro. Para medirlo se buscaron los rayos que, al escapar, apuntan hacia la fuente alineada con el eje óptico. La sombra ocupa un radio angular de **8,29°**. El anillo se forma bastante más afuera del borde oscuro, aproximadamente a tres cuartos del camino del centro al borde superior de la imagen. [Perlick desarrolla la ecuación de lente para geometrías esféricas](https://arxiv.org/abs/gr-qc/0307072).

### Cómo se calcula la vuelta

La cámara siempre mira al centro. Por simetría esférica, al girar la posición del observador alrededor de Schwarzschild se puede rotar todo el mapa de direcciones de escape por el mismo ángulo. El código calcula el trazado una vez y desplaza la longitud del panorama en cada cuadro. El esquema avanza con esa misma fase.

La animación compara lo que verían observadores estáticos situados en distintos azimuts. Los 48 segundos fijan el ritmo de reproducción. Para simular una cámara que viaja en una órbita física también habría que transformar su tétrada e incluir la aberración debida a su velocidad.

Para generar la vista de la cámara desde la raíz, sin el esquema lateral añadido para la documentación, ejecutá

```bash
python Plots/RayTracing/lensing.py schwarzschild --fondo cielo --animar --radio 35 --fov 57 --giro 0 --fase 0 --resolucion 640 640 --ss 2 --fps 24 --segundos 48 --guardar
```

### Qué se puede cambiar en [lensing.py](lensing.py)

| Opción | Uso |
| --- | --- |
| Métrica | `schwarzschild`, `rn`, `hayward`, `hayward_regular`, `minkowski`, `ds`, `ads`, `flrw_cerrado`, `flrw_plano` o `flrw_abierto`. Los ejemplos FLRW de este selector usan $`a=1`$. |
| `--fondo` | `cielo`, `gaia`, `estrellas`, `grilla_esferica` o `grilla`. La grilla plana necesita la posición de escape y solo admite imágenes fijas. |
| `--resolucion ANCHO ALTO` y `--ss` | Con `--ss 2` se promedian cuatro muestras por píxel. Para MP4 usá dimensiones pares. |
| `--radio`, `--escape` y `--fov` | Radio del observador, corte exterior y apertura vertical en grados. Los radios deben estar en el dominio estático de la carta. |
| `--giro` y `--fase` | Orientación del panorama y longitud inicial en grados. |
| `--no-simetria` | Usa el integrador general para contrastar la reducción orbital. Empezá con una resolución chica. |

Para probar el efecto del núcleo regular, usá `python Plots/RayTracing/lensing.py hayward_regular --fondo grilla_esferica --resolucion 600 600 --ss 2`. El caso `hayward_regular` tiene $`\ell/M=1`$ y carece de horizonte. Los rayos pueden volver a salir de la región central.

## Lente de Kerr

| Grilla esférica | Vía Láctea |
|:---:|:---:|
| [![Meridianos y paralelos desviados en Kerr](../graficos/raytracing/kerr_grilla_esferica.png)](../graficos/raytracing/kerr_grilla_esferica.png) | [![Imagen de la Vía Láctea sobre el mismo mapa de Kerr](../graficos/raytracing/kerr_cielo.png)](../graficos/raytracing/kerr_cielo.png) |

> *La misma cámara observa dos fondos con a = 0,9, inclinación de 77°, radio de 35 M y apertura de 47°. La grilla permite seguir las distorsiones que cuesta identificar en la Vía Láctea.*

Fijate en el contorno de la sombra. **El lado izquierdo se ve más plano que el derecho** y el centro de la sombra está desplazado hacia la derecha del encuadre. Los fotones que giran a favor y en contra de la rotación del agujero negro tienen distintas condiciones de captura. Esta asimetría se aprecia mejor cuando miramos cerca del plano ecuatorial y disminuye al acercarnos al eje. [Perlick y Tsupko explican la forma de la sombra de Kerr](https://arxiv.org/pdf/2105.07101#page=22).

[`kerr_lensing.py`](kerr_lensing.py) calcula un mapa de direcciones con [el trazador de Kerr](../../Solver/README.md#separación-en-kerr). Se puede cambiar el fondo manteniendo ese mapa. La inclinación se mide desde el eje de rotación, de modo que $`0^\circ`$ es la vista polar.

```python
from Plots.RayTracing import kerr_lensing

kerr_lensing.main(a=0.9, inclinacion=77., radio=35., fov=47.,
                  resolucion=(960, 960), fondos=("grilla_esferica", "cielo"),
                  save=True)
```

Para una sola vista usá `fondo="estrellas"` en lugar de `fondos`. Los panoramas, sus licencias y la opción de usar una imagen propia están en [fondos](fondos/README.md).

### Kerr casi desde el eje

| Grilla esférica | Vía Láctea |
|:---:|:---:|
| [![Los meridianos se retuercen al acercarse a la sombra de Kerr](../graficos/raytracing/kerr_cenital.png)](../graficos/raytracing/kerr_cenital.png) | [![La franja luminosa de la Vía Láctea forma un anillo alrededor de la sombra casi circular](../graficos/raytracing/kerr_cenital_cielo.png)](../graficos/raytracing/kerr_cenital_cielo.png) |

> *Cámara a 0,1° del eje de Kerr, con a = 0,9, radio de 35 M y apertura de 54°. Las dos vistas usan el mismo mapa de rayos y cuatro muestras por píxel. A la derecha, el centro de la Vía Láctea queda detrás del agujero negro.*
>
> Cielo de [ESO/S. Brunier](fondos/README.md), orientado y reproyectado por RG.

La sombra vuelve a verse casi circular. Para reconocer el **arrastre de referencia** (*frame dragging*), seguí los meridianos desde el borde de la imagen hacia el centro. A medida que se acercan a la sombra, se retuercen en el sentido que impone el giro de Kerr. El [campo de flechas del embedding](../Embedding/README.md#kerr--arrastre-de-referencia) muestra cómo cambia con el radio la velocidad angular de un observador de momento angular nulo.

Más afuera, las líneas de la grilla se estiran alrededor de una circunferencia casi completa. Es la **curva crítica primaria**, la generalización del anillo de Einstein a esta configuración. En este mapa su distancia angular al centro es de unos **21,74°**. La pequeña inclinación permite distinguir la deformación de la grilla aun cuando la sombra se ve prácticamente simétrica. [Bozza estudia las curvas críticas y las cáusticas de Kerr](https://arxiv.org/pdf/0806.4102#page=13).

## Disco de acreción

<p align="center">
  <a href="../graficos/raytracing/kerr_disco.mp4"><img src="../graficos/raytracing/kerr_disco.webp" alt="Disco de Kerr visto casi de canto, con imágenes del lado lejano sobre la región central"></a>
</p>

[Video en 1080p](../graficos/raytracing/kerr_disco.mp4) · [Parámetros de la portada](../../README.md#primer-render) · Cielo de [NASA SVS / Ernie Wright](fondos/README.md).

### Dónde nace la luz

[`kerr_disco.py`](kerr_disco.py) fija el borde interior en la órbita circular estable más interna, el ISCO. Para $`a=0.9`$ y rotación prógrada, $`r_{\mathrm{ISCO}}\simeq2.321M`$. La portada usa $`r_{\mathrm{out}}=16M`$. Aunque un rayo pase muy cerca del horizonte, su punto de emisión puede estar bastante más lejos. Así se forman los arcos del lado posterior.

El parámetro `espesor` fija el máximo de $`H/r`$ en el modelo de fotosfera. Con `0` se intersecta el plano ecuatorial. Para espesor positivo se buscan entradas en las dos caras, cuya altura se anula en ambos extremos. La franja exterior se vuelve gradualmente transparente y allí se consulta una segunda intersección o el cielo de fondo.

### Por qué un lado brilla más

La velocidad angular ecuatorial en unidades $`M=1`$ es $`\Omega=1/(r^{3/2}+a)`$. El render aplica esa ley al material de la fotosfera y normaliza su cuadrivelocidad con la métrica local. Para el vector de onda $`k`$ y las cuadrivelocidades del observador y del emisor, el cociente de frecuencias es

```math
g=\frac{\nu_{\mathrm{obs}}}{\nu_{\mathrm{em}}}
=\frac{(k_\mu u^\mu)_{\mathrm{obs}}}{(k_\mu u^\mu)_{\mathrm{em}}},
\qquad I_{\mathrm{obs}}=g^4 I_{\mathrm{em}}.
```

La expresión para la intensidad integrada en frecuencia incorpora el corrimiento gravitacional y el efecto Doppler. La rotación de Kerr ya interviene en las trayectorias y en la métrica. El lado que se aproxima a la cámara sigue brillante aunque las manchas individuales lo atraviesen.

El perfil radial parte del [flujo de Page y Thorne](https://articles.adsabs.harvard.edu/pdf/1974ApJ...191..499P) con torque nulo en el ISCO. El código normaliza su máximo y usa tres muestras de la ley de Planck para elegir el color. Sin una masa y una tasa de acreción físicas, la temperatura y la exposición son parámetros de visualización.

### Qué evoluciona en cada cuadro

El mapa almacena $`(\Delta t,r,\phi,g)`$ por impacto. Al trazar hacia el pasado, $`\Delta t`$ es negativo y cada punto se evalúa en $`t_{\mathrm{em}}=t_{\mathrm{obs}}+\Delta t`$. Dos caminos ópticos pueden mostrar la misma región del disco en instantes diferentes.

La textura combina fluctuaciones de varias escalas que se desplazan con $`\Omega(r)`$ y se renuevan. La vida de $`0.3`$ órbitas locales está inspirada en [Schnittman, Krolik y Hawley, ecuación 36](https://arxiv.org/pdf/astro-ph/0606615#page=21). Es una elección para el patrón de brillo, sin resolver la dinámica del plasma.

| Cambio | Consecuencia |
| --- | --- |
| `a`, `inclinacion`, `radio`, `fov`, `resolucion`, `r_out` o `espesor` | Cambia la geometría del mapa. Si existe una caché compatible, se reutiliza. |
| `borde` | Cambia el conjunto de píxeles que necesitan un segundo cruce. Se conserva el primer mapa. |
| `fondo`, `exposicion`, `exposicion_cielo`, `contraste`, `vida` o `semilla` | Cambia la composición o la textura. `contraste=0` permite aislar el perfil radial. |
| `velocidad`, `fps` y `segundos` | Ajustan el tiempo coordenado por segundo de video, la frecuencia de cuadros y la duración. |

Los dos programas de Kerr guardan mapas independientes. El de cielo contiene direcciones finales. El de disco necesita además los impactos. [`_kerr.py`](_kerr.py) reúne el tratamiento del fondo y la alternativa de trazado general.
