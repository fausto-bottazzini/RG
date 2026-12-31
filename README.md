# RG · Relatividad general

<p align="center">
  <a href="Plots/graficos/raytracing/kerr_disco.mp4"><img src="Plots/graficos/raytracing/kerr_disco.webp" alt="Disco de acreción en rotación alrededor de un agujero negro de Kerr, con el lado izquierdo más brillante"></a>
</p>

> *Disco de acreción alrededor de un agujero negro de Kerr · a/M = 0,9 · inclinación de 77°*
>
> *El arco superior muestra la parte del disco que queda detrás del agujero negro. A la izquierda, el gas se acerca a la cámara y su luz llega con mayor intensidad.*
>
> [Video en 1080p](Plots/graficos/raytracing/kerr_disco.mp4) · [Cómo se calculó](Plots/RayTracing/README.md#disco-de-acreción) · [Cielo de NASA SVS / Ernie Wright](Plots/RayTracing/fondos/README.md)

RG es un proyecto en Python para explorar cómo una métrica determina las trayectorias de la materia y la luz. Permite calcular tensores, integrar geodésicas y construir imágenes desde la posición de un observador. Los ejemplos usan unidades geométricas $`G=c=1`$ y signatura $`(-,+,+,+)`$.

## La gravedad como geometría

La relatividad general describe la gravedad a través de la geometría del espacio-tiempo. Las **ecuaciones de campo de Einstein** relacionan la curvatura de esa geometría con la distribución de materia y energía. En las unidades que usamos en RG se escriben

```math
R_{\mu\nu}-\frac{1}{2}R\,g_{\mu\nu}+\Lambda g_{\mu\nu}=8\pi T_{\mu\nu}.
```

El tensor de Ricci $`R_{\mu\nu}`$ y el escalar de curvatura $`R`$ se calculan a partir de la métrica $`g_{\mu\nu}`$. El tensor de energía-momento $`T_{\mu\nu}`$ describe cómo se distribuyen y fluyen la energía y el momento de la materia y los campos. $`\Lambda`$ es la constante cosmológica.

La **métrica** a su vez nos permite medir tiempos y distancias. Si dos eventos cercanos están separados por un desplazamiento $`dx^\mu`$, el intervalo entre ellos es

```math
ds^2=g_{\mu\nu}\,dx^\mu dx^\nu
```

Una partícula en caída libre sigue una **geodésica temporal**. A lo largo de su trayectoria, $`ds^2=-d\tau^2`$, donde $`\tau`$ es el tiempo que marca un reloj que viaja con ella. La luz en el vacío sigue **geodésicas nulas**, para las que $`ds^2=0`$.

En RG partimos de una métrica conocida y seguimos esas geodésicas. Para dibujar una órbita elegimos dónde empieza una partícula y con qué velocidad. Para construir una imagen empezamos en la cámara y seguimos la luz hacia el pasado hasta averiguar de dónde vino.

Para profundizar en la relación entre la métrica, la curvatura y el movimiento en caída libre, se pueden consultar los capítulos 2 y 3 de las [notas de relatividad general de Sean Carroll](https://arxiv.org/abs/gr-qc/9712019).

## Tres formas de mirar la misma física

<table>
  <tr>
    <th width="33.33%" align="center"><a href="Plots/Embedding/README.md">Geometría espacial</a></th>
    <th width="33.33%" align="center"><a href="Visualizador/README.md">Partículas de prueba</a></th>
    <th width="33.33%" align="center"><a href="Plots/RayTracing/README.md">Luz recibida por la cámara</a></th>
  </tr>
  <tr>
    <td align="center"><a href="Plots/Embedding/README.md"><img src="Plots/graficos/portada/kerr_orbitas.webp" width="310" alt="Órbitas sobre una sección ecuatorial de Kerr"></a></td>
    <td align="center"><a href="Visualizador/README.md"><img src="Plots/graficos/portada/kerr_particulas.webp" width="310" alt="Partículas que orbitan alrededor del horizonte de Kerr"></a></td>
    <td align="center"><a href="Plots/RayTracing/README.md"><img src="Plots/graficos/portada/kerr_cielo.webp" width="310" alt="Rotación lenta de la Vía Láctea detrás de la lente de Kerr"></a></td>
  </tr>
  <tr>
    <td align="center">¿Qué cambia al orbitar a favor o en contra del giro del agujero negro?</td>
    <td align="center">¿Cómo se mueven las partículas fuera del plano ecuatorial?</td>
    <td align="center">¿De qué dirección del cielo viene cada rayo?</td>
  </tr>
</table>

## Mapa del repositorio

| Directorio | Qué se encuentra ahí |
| --- | --- |
| [Metricas](Metricas/README.md) | Elementos de línea, coordenadas y parámetros desde Minkowski hasta Kerr y FLRW. |
| [Tensores](Tensores/README.md) | De la matriz métrica a los símbolos de Christoffel, Riemann, Ricci y el escalar de curvatura. |
| [Solver](Solver/README.md) | Ecuaciones de movimiento, condiciones iniciales, integradores, simetrías, eventos y pruebas numéricas. |
| [Visualizador](Visualizador/README.md) | Proyección de trayectorias, escenas 3D, cámara, muestreo de fondos y composición. |
| [Plots/Embedding](Plots/Embedding/README.md) | Secciones espaciales, órbitas y comparación de geometrías en expansión. |
| [Plots/RayTracing](Plots/RayTracing/README.md) | Lentes gravitacionales, [cámara en órbita](Plots/RayTracing/README.md#una-vuelta-alrededor-de-schwarzschild) y disco de acreción. |
| [Tests](Tests/) | Identidades tensoriales, conservación de invariantes, superficies de embedding y comparación entre trazadores. |
| [Benchmarks](Benchmarks/) | Tiempos de trazado y uso de memoria en CPU. |

Para seguir el cálculo de principio a fin, empezá por [la métrica](Metricas/schwarzschild.py), pasá a [la ecuación geodésica](Solver/geodesica.py) y probá [una órbita con control del error](Solver/README.md#una-órbita-de-control). Las escenas 3D de Kerr tienen su propio [script de partículas y precesión](Plots/geodesicas_kerr.py).

## Primer render

Desde la raíz del repositorio, con Python 3.11 y un entorno virtual activo, instalá las dependencias y generá una imagen de Schwarzschild.

```bash
python -m pip install -r requirements.txt
python Plots/RayTracing/lensing.py schwarzschild --fondo cielo --resolucion 640 640 --ss 1 --guardar
```

El archivo se guarda en `Plots/graficos/lensing_schwarzschild_cielo.png`. Si omitís `--guardar`, se abre la vista interactiva. La primera ejecución puede tardar más por el cálculo simbólico y la compilación con Numba. El trazado se ejecuta en CPU.

Para reproducir el disco de la portada, ejecutá este bloque de Python desde la raíz. En una primera prueba podés bajar `resolucion` a `(640, 360)`.

```python
from Plots.RayTracing.kerr_disco import main

main(a=0.9, inclinacion=77., resolucion=(1920, 1080), radio=35.,
     fov=37., r_out=16., espesor=0.06, fondo="estrellas",
     fps=30, segundos=6., velocidad=10., ani=True, save=True)
```

El video se escribe en `Plots/graficos/kerr_disco.mp4`. Si ya existe, se reemplaza. Para explorar los parámetros sin guardar el archivo, usá `save=False`. Los gráficos de la documentación se guardan por separado en [portada](Plots/graficos/portada/), [embedding](Plots/graficos/embedding/) y [ray tracing](Plots/graficos/raytracing/).

## Validación física y numérica

Las [pruebas](Tests/) contrastan las órbitas, la geometría y la sombra de Schwarzschild con resultados analíticos. También verifican la conservación de la constante de Carter y comparan el trazador general con los métodos optimizados para simetría esférica y Kerr.

`pytest` está incluido en [requirements.txt](requirements.txt). Para ejecutar todas las pruebas desde la raíz, usá el mismo entorno del primer render.

```bash
python -m pytest -q Tests
```

## Alcance del modelo

Las partículas y los fotones recorren el espacio-tiempo sin modificar su geometría. El disco combina geodésicas nulas con un modelo de emisión y una textura variable. La evolución del gas y los campos magnéticos queda fuera de esta simulación.

El motor está diseñado para ejecutarse íntegramente en **CPU**. Algunos parámetros, como el tamaño de los lotes de rayos y la cantidad de hilos del codificador de video, se ajustaron mediante pruebas en el equipo de desarrollo. Los valores que dan el mejor rendimiento pueden variar según el procesador y la memoria disponible. El [benchmark de ray tracing](Solver/README.md#rendimiento) permite medir el trazador general y las rutas optimizadas en tu equipo.

Una implementación para **GPU** podría acelerar el trazado al procesar muchos rayos en paralelo. Para aprovecharla habría que adaptar la distribución del trabajo y el acceso a memoria, especialmente porque algunos rayos necesitan muchos más pasos de integración que otros.

## Licencia y créditos

El código y la documentación original de RG se distribuyen bajo la [licencia MIT](LICENSE).

Los panoramas de ESO/S. Brunier y NASA SVS / Ernie Wright conservan sus propias condiciones de uso. Consultá las [fuentes y los créditos de los fondos](Plots/RayTracing/fondos/README.md) antes de reutilizarlos o publicar imágenes y videos que los incluyan.
