[RG](../../README.md) / **Embedding** · [Métricas](../../Metricas/README.md) · [Escenas 3D](../../Visualizador/README.md) · [Ray tracing](../RayTracing/README.md)

# Cómo dibujar una sección del espacio

Imaginá dos circunferencias concéntricas alrededor de un agujero negro. Si dividís sus perímetros por $`2\pi`$, obtenés sus radios de circunferencia. ¿Qué distancia medirías con una regla al recorrer el camino radial entre ellas?

En el espacio plano basta restar los radios. En una sección espacial de Schwarzschild la distancia es mayor. Un *embedding* isométrico representa esa geometría mediante una superficie que conserva tanto los perímetros como las distancias sobre ella. La pendiente permite acomodar la distancia radial adicional.

## Schwarzschild · dos destinos desde el mismo punto

<p align="center">
  <img src="../graficos/embedding/schwarzschild.webp" alt="Dos geodésicas temporales de Schwarzschild parten juntas. La celeste vuelve a alejarse y la naranja cae hacia el horizonte.">
</p>

> *Las dos partículas parten a doce radios gravitacionales del centro, sin velocidad radial inicial. La celeste alcanza una distancia mínima de unos 7,09 radios gravitacionales y vuelve a alejarse. La naranja parte con un 3,9 % menos de momento angular por unidad de masa y cae hacia el horizonte.*

Las curvas se calculan en el espacio-tiempo de cuatro dimensiones y después se proyectan sobre la sección ecuatorial. La altura del dibujo codifica distancias espaciales. El movimiento se obtiene de la [ecuación geodésica](../../Solver/README.md#ecuaciones-y-condiciones-iniciales), sin aplicar ninguna fuerza que empuje las partículas cuesta abajo.

En la animación se compara a cada partícula tras el mismo tiempo propio transcurrido desde la partida. El integrador se detiene para la naranja apenas por fuera del horizonte, donde las coordenadas de Schwarzschild se vuelven singulares.

## Del tensor a la superficie

[`crear_escena`](_common.py) toma una sección a tiempo fijo en el plano ecuatorial. Las dos coordenadas libres son una coordenada radial $`q`$ y el ángulo azimutal $`\phi`$. Cuando la sección tiene simetría axial y el término cruzado se anula, su elemento de línea es

```math
\mathrm{d}l^2 = g_{qq}(q)\,\mathrm{d}q^2 + g_{\phi\phi}(q)\,\mathrm{d}\phi^2.
```

Buscamos una superficie de revolución cuyo radio sea $`\rho(q)`$ y cuya altura sea $`z(q)`$. Un punto de esa superficie tiene coordenadas

```math
(X,Y,Z) = \bigl(\rho(q)\cos\phi,\;\rho(q)\sin\phi,\;z(q)\bigr).
```

Para conservar el perímetro de cada circunferencia y la distancia radial entre circunferencias vecinas deben cumplirse dos condiciones.

```math
\begin{aligned}
\rho(q)^2 &= g_{\phi\phi}(q), \qquad \rho(q)\geq 0, \\
\left(\frac{\mathrm{d}z}{\mathrm{d}q}\right)^2
&= \epsilon\left[g_{qq}(q)-
\left(\frac{\mathrm{d}\rho}{\mathrm{d}q}\right)^2\right].
\end{aligned}
```

El parámetro `signo_z` determina el signo $`\epsilon`$ de la contribución vertical a la distancia. Con $`+1`$ usamos el espacio euclídeo habitual. Con $`-1`$ restamos el cuadrado del desplazamiento vertical al calcular el intervalo. Esta segunda opción permite representar las secciones abiertas de FLRW y anti-de Sitter. En esos dibujos medir con una regla euclídea sobre la superficie daría una distancia incorrecta.

[`Embedding`](../../Visualizador/embedding.py) estima la derivada del radio por diferencias finitas e integra la altura por trapecios. `power` concentra muestras cerca del extremo interior. Si el lado derecho de la segunda ecuación se vuelve negativo más allá de la tolerancia, la superficie elegida no puede reproducir la geometría en todo el intervalo.

### Una comprobación en Schwarzschild

En el ecuador, el radio de circunferencia coincide con la coordenada radial. Con el signo euclídeo obtenemos

```math
\begin{aligned}
\left(\frac{\mathrm{d}z}{\mathrm{d}r}\right)^2
&= \frac{1}{1-2M/r}-1 = \frac{2M}{r-2M},\\
z(r) &= 2\sqrt{2M(r-2M)}.
\end{aligned}
```

Esta superficie es el **paraboloide de Flamm**. La expresión elige altura cero en el horizonte. El cálculo numérico empieza un poco más afuera y fija allí el cero de altura.

## Kerr · arrastre de referencia

| Arrastre de referencia | Dos partículas en caída |
|:---:|:---:|
| ![Campo de flechas tangentes alrededor del eje de Kerr](../graficos/embedding/kerr_arrastre.png) | ![Dos caídas en Kerr. La partícula naranja invierte el sentido de su giro antes del corte interior.](../graficos/embedding/kerr_caidas.webp) |

> *Ambas vistas usan el mismo encuadre y un spin adimensional de 0,9. A la izquierda, las flechas muestran el giro de los observadores de momento angular nulo. A la derecha, la celeste parte a favor del giro y la naranja en sentido contrario. Seguí la naranja cerca del centro para ver cómo cambia de sentido.*

La superficie por sí sola pierde una parte importante de la información de Kerr. Al fijar el tiempo desaparece el término que mezcla tiempo y azimut. Para recuperarlo en el dibujo, [`dibujar_arrastre`](kerr.py) consulta la métrica completa y calcula la velocidad angular de un observador con momento angular axial nulo, conocido como ZAMO.

```math
\omega = \frac{\mathrm{d}\phi}{\mathrm{d}t}\bigg|_{p_\phi=0}
       = -\frac{g_{t\phi}}{g_{\phi\phi}}.
```

El arrastre se intensifica hacia el agujero negro. Las longitudes de las flechas tienen una escala comprimida y un mínimo visible para distinguir las más lejanas. Indican el sentido y la variación relativa del giro.

En la animación de la derecha ambas partículas parten con componentes azimutales de igual magnitud y signo opuesto. La comparación usa el mismo **tiempo coordenado** para ambas. La naranja empieza a girar en sentido positivo cerca de $`r=2.71M`$, aunque su momento angular conservado sigue siendo negativo. En Kerr, el signo de la velocidad angular y el del momento angular pueden diferir.

## El centro de Hayward

<p align="center">
  <img src="../graficos/embedding/comparacion_hayward.png" alt="Comparación de las secciones espaciales con parámetro de Hayward cero, 0,6 y 1">
</p>

> *De izquierda a derecha, Schwarzschild, Hayward con horizontes y Hayward sin horizontes. Los dos modelos de Hayward tienen un centro regular. Solo en el tercero podemos seguir esta superficie desde el exterior hasta las inmediaciones del centro.*

**¿Qué significa que el centro sea regular?** En el [modelo de Hayward](https://arxiv.org/abs/gr-qc/0506126), para $`\ell>0`$ la curvatura permanece finita al acercarnos al centro. Podemos comprobarlo con el escalar de Kretschmann, que se obtiene contrayendo el tensor de Riemann consigo mismo.

```math
\begin{aligned}
K &= R_{\mu\nu\rho\sigma}R^{\mu\nu\rho\sigma},\\
K_{\mathrm{Schwarzschild}}(r) &= \frac{48M^2}{r^6},\\
\lim_{r\to 0}K_{\mathrm{Hayward}}(r) &= \frac{24}{\ell^4}.
\end{aligned}
```

**¿Por qué los dos primeros dibujos se parecen tanto?** El dibujo solo recoge la parte exterior conectada de una sección a tiempo estático fijo. En los dos primeros casos esa sección llega hasta el horizonte exterior. Entre los horizontes de Hayward la coordenada radial pasa a ser temporal, así que no podemos continuar la misma superficie espacial hacia el núcleo. La curvatura en el horizonte es finita.

En el tercer caso, con $`\ell=M`$, no hay horizontes. La geometría se aproxima a la de de Sitter cerca del origen y el perfil se cierra suavemente. [Ver la función métrica y la condición para que haya horizontes](../../Metricas/README.md).

## Tres universos en expansión

<p align="center">
  <img src="../graficos/embedding/comparacion_flrw.webp" alt="Secciones cerrada, plana y abierta de FLRW que se expanden con el mismo factor de escala">
</p>

> *Entre el inicio y el final se duplican las distancias propias en las tres secciones. El disco central crece y sigue plano.*

El ejemplo mantiene fijo el intervalo de coordenadas comóviles y usa $`a(t)=1+t/10`$ desde $`t=0`$ hasta $`t=10`$. Cada superficie se amplía por el factor $`a(t)/a(t_0)`$. Así se distinguen [expansión y curvatura espacial](../../Metricas/README.md#expansión-de-un-universo-plano).

Para mostrar una geodésica en una cosmología dinámica, [`geodesicas.py`](geodesicas.py) integra el movimiento con la métrica dependiente del tiempo y proyecta la trayectoria sobre una sección de referencia tomada en el instante inicial.

## Reproducir las escenas

<details>
<summary>Condiciones iniciales y código de las tres escenas</summary>

Desde la raíz del proyecto, este ejemplo reconstruye las trayectorias de la página con [las funciones comunes](./_common.py). Cada fila de datos contiene el radio inicial, las componentes radial y azimutal de la cuadrivelocidad y el nombre de la curva. El código ajusta la componente temporal para normalizar cada cuadrivelocidad. Usamos $`M=1`$. Para una vista rápida podés usar `save=False, show=True` antes de exportar la malla completa.

```python
from Metricas.schwarzschild import Schwarzschild
from Metricas.kerr import Kerr
from Plots.Embedding._common import crear_escena, agregar_geodesicas, presentar
from Plots.Embedding.kerr import dibujar_arrastre

def escena(metrica, r_min):
    return crear_escena(metrica, r_min, 15., power=2.6, nq=288,
                        nphi=240, figsize=(8.4, 6), cmap="inferno_r")

sch = escena(Schwarzschild(1.), 2.001)
agregar_geodesicas(sch, [(12., 0., 0.0256, "Órbita ligada"),
                         (12., 0., 0.0246, "Caída")],
                   tipo="timelike", lambda_max=240.)
presentar(sch, "sch_geodesicas", ani=True, frames=240, estela=165,
          elev=32, azim=-57, save=True, show=False)

campo = escena(Kerr(1., 0.9), 1.437)
dibujar_arrastre(campo, nr=7, nphi=12)
presentar(campo, "kerr_campo", elev=32, azim=-57, save=True, show=False)

caidas = escena(Kerr(1., 0.9), 1.437)
agregar_geodesicas(caidas, [(12., 0., 0.016, "Prógrada"),
                            (12., 0., -0.016, "Retrógrada")],
                   tipo="timelike", lambda_max=110.)
for curva in caidas.geodesicas:
    curva.parametro = curva.resultado.y[0].copy()  # Sincronizar en t
presentar(caidas, "kerr_caidas", ani=True, frames=192, estela=183,
          elev=32, azim=-57, save=True, show=False)
```

[`presentar`](_common.py) exporta PNG o MP4 en `Plots/graficos/`. Para la documentación se centró cada vista según la proyección de la malla, se ajustó la escala de las flechas y se exportaron las animaciones en WebP.

</details>

| Script | Otras escenas |
| --- | --- |
| [comparacion.py](comparacion.py) | `hayward()`, `flrw(ani=True)`, `metricas()` y `kerr()` comparan superficies. |
| [geodesicas.py](geodesicas.py) | `schwarzschild_orbitas()`, `schwarzschild_lensing()`, `rn_orbitas()`, `hayward_orbitas()` y `cosmologia("abierto")`. |
| [kerr.py](kerr.py) | `main(ani=True)` superpone una caída retrógrada y el campo de arrastre. |

El [trazado de rayos](../RayTracing/README.md) permite pasar de estas secciones espaciales a la imagen que recibiría una cámara.
