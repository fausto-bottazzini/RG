# RG · Relatividad general

¿Por qué podemos ver la parte de un disco de acreción que queda detrás de un agujero negro?

[![Disco de acreción en rotación alrededor de un agujero negro de Kerr, con el lado izquierdo más brillante](Plots/graficos/kerr_disco.webp)](Plots/graficos/kerr_disco.mp4)

**Kerr · $a/M=0.9$ · inclinación de $77^\circ$** · [Video en 1080p](Plots/graficos/kerr_disco.mp4) · [Cómo se calculó](Plots/RayTracing/README.md#disco-de-acreción)

El arco superior es luz del propio disco desviada por la gravedad. La zona brillante se mantiene a la izquierda mientras el gas gira porque de ese lado el material se acerca a la cámara. El cielo se obtuvo del [mapa estelar de NASA SVS y Ernie Wright](Plots/RayTracing/fondos/README.md).

RG es un proyecto en Python para explorar cómo una métrica determina las trayectorias de la materia y la luz. Permite calcular tensores, integrar geodésicas y construir imágenes desde la posición de un observador. Los ejemplos usan unidades geométricas $G=c=1$ y signatura $(-,+,+,+)$.

## Tres formas de mirar la misma física

| [Geometría espacial](Plots/Embedding/README.md) | [Partículas de prueba](Visualizador/README.md) | [Luz recibida por la cámara](Plots/RayTracing/README.md) |
|:---:|:---:|:---:|
| [![Órbitas sobre una sección ecuatorial de Kerr](Plots/graficos/kerr_orbitas.webp)](Plots/Embedding/README.md) | [![Conjunto de partículas en torno al horizonte de Kerr](Plots/graficos/kerr_particulas.webp)](Visualizador/README.md) | [![Cielo deformado por la lente de Kerr](Plots/graficos/kerr_cielo.png)](Plots/RayTracing/README.md) |
| ¿Cuánta distancia hay entre dos circunferencias? | ¿Cómo evolucionan las órbitas inclinadas? | ¿De qué dirección del cielo viene cada rayo? |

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

El video se escribe en `Plots/graficos/kerr_disco.mp4`. Si ya existe, se reemplaza. Para explorar los parámetros sin sobrescribir el archivo, usá `save=False`. Las vistas animadas de la documentación son versiones WebP reducidas de las escenas.

## Mapa del repositorio

| Directorio | Qué se encuentra ahí |
| --- | --- |
| [Metricas](Metricas/README.md) | Elementos de línea, coordenadas y parámetros desde Minkowski hasta Kerr y FLRW. |
| [Tensores](Tensores/README.md) | De la matriz métrica a los símbolos de Christoffel, Riemann, Ricci y el escalar de curvatura. |
| [Solver](Solver/README.md) | Ecuaciones de movimiento, condiciones iniciales, integradores, simetrías, eventos y pruebas numéricas. |
| [Visualizador](Visualizador/README.md) | Proyección de trayectorias, escenas 3D, cámara, muestreo de fondos y composición. |
| [Plots/Embedding](Plots/Embedding/README.md) | Secciones espaciales, órbitas y comparación de geometrías en expansión. |
| [Plots/RayTracing](Plots/RayTracing/README.md) | Lentes gravitacionales, [cámara en órbita](Plots/RayTracing/README.md#una-vuelta-alrededor-de-schwarzschild) y disco de acreción. |

Para seguir el cálculo de principio a fin, empezá por [la métrica](Metricas/schwarzschild.py), pasá a [la ecuación geodésica](Solver/geodesica.py) y probá [una órbita con control del error](Solver/README.md#una-órbita-de-control). Las escenas 3D de Kerr tienen su propio [script de partículas y precesión](Plots/geodesicas_kerr.py).

## Archivos y alcance

Las figuras y los videos se guardan en `Plots/graficos/`. [config.py](config.py) elige `E:/Cache_RG` si existe y, en caso contrario, `cache/` dentro del proyecto. Los mapas de rayos se pueden reconstruir. Los [panoramas y sus créditos](Plots/RayTracing/fondos/README.md) forman parte de las entradas.

La métrica está prescrita. Las partículas y los fotones la recorren sin modificarla. El disco combina geodésicas nulas con un modelo de emisión y una textura variable. La evolución del gas y los campos magnéticos queda fuera de esta simulación.
