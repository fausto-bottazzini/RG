[RG](../../README.md) / **Embedding** · [Métricas](../../Metricas/README.md) · [Escenas 3D](../../Visualizador/README.md) · [Ray tracing](../RayTracing/README.md)

# Cómo dibujar una sección del espacio

Imaginá que rodeás un agujero negro con dos circunferencias concéntricas. Podés deducir sus radios dividiendo cada perímetro por $2\pi$. Si después medís la distancia radial entre ellas con una regla, ¿coincide con la diferencia de esos radios?

Un *embedding* isométrico busca una superficie que reproduzca ambas medidas. En Schwarzschild, cerca del horizonte, la distancia radial es mayor de lo que sugiere la diferencia de perímetros. La superficie se inclina para dar lugar a esa distancia adicional.

![Dos geodésicas ecuatoriales de Kerr con velocidades azimutales iniciales opuestas](../graficos/kerr_orbitas.webp)

**Kerr, $a=0.9$.** Las dos partículas parten de $r=12M$ con la misma componente radial y componentes azimutales opuestas. La celeste comienza en sentido prógrado y la amarilla en sentido retrógrado. La altura de la superficie representa geometría espacial. Las trayectorias se calculan en el espacio-tiempo de cuatro dimensiones y luego se proyectan.

## Del tensor a la superficie

[`crear_escena`](_common.py) fija $t=t_0$ y $\theta=\pi/2$. Suponiendo simetría axial y $g_{q\phi}=0$, la sección queda descrita por

$$
dl^2=g_{qq}(q)\,dq^2+g_{\phi\phi}(q)\,d\phi^2.
$$

En una superficie de revolución $X=\rho(q)\cos\phi$, $Y=\rho(q)\sin\phi$, $Z=z(q)$, el radio de cada circunferencia está fijado por su perímetro. Igualando los coeficientes de la métrica se obtiene

$$
\rho=\sqrt{g_{\phi\phi}},\qquad
\left(\frac{dz}{dq}\right)^2=\epsilon\left[g_{qq}-\left(\frac{d\rho}{dq}\right)^2\right].
$$

[`Embedding`](../../Visualizador/embedding.py) estima la derivada con diferencias finitas e integra el perfil por trapecios. `power` concentra más muestras cerca del extremo inferior. El cálculo se detiene si el radicando resulta negativo más allá de la tolerancia.

- Con `signo_z=1` se usa el espacio euclídeo $dX^2+dY^2+dZ^2$.
- Con `signo_z=-1` se usa $dX^2+dY^2-dZ^2$. Matplotlib dibuja las coordenadas en pantalla de la misma forma, pero para medir longitudes hay que aplicar ese signo. Se usa en la sección abierta de FLRW y en anti-de Sitter.

En Schwarzschild, $\rho=r$ y $g_{rr}=(1-2M/r)^{-1}$. Integrando desde el horizonte se obtiene el paraboloide de Flamm, $z=2\sqrt{2M(r-2M)}$, salvo una traslación vertical. El código comienza ligeramente por fuera de $2M$ para evitar el polo de la coordenada radial.

## El centro de Hayward

![Tres secciones de Hayward, con dos superficies truncadas en el horizonte y un núcleo continuo en la tercera](../graficos/comparacion_hayward.png)

Con $M=1$ y el mismo radio exterior, de izquierda a derecha se muestran $\ell=0$, $0.6$ y $1$. Las dos primeras superficies terminan cerca del horizonte exterior. La tercera permite seguir la sección estática casi hasta $r=0$. El borde de una superficie indica hasta dónde se pudo construir esa sección en la carta elegida. [Ver la función métrica de Hayward](../../Metricas/README.md).

## Tres universos en expansión

![Secciones cerrada, plana y abierta de FLRW que se expanden con el mismo factor de escala](../graficos/comparacion_flrw.webp)

En los tres casos se mantiene el mismo intervalo de coordenadas comóviles y se prescribe $a(t)=1+t/10$. Entre $t=0$ y $t=10$ las distancias propias se duplican. El disco central crece y sigue plano. La comparación separa [expansión y curvatura espacial](../../Metricas/README.md#expansión-de-un-universo-plano).

Para esta animación basta escalar cada superficie por $a(t)/a(t_0)$. Al mostrar una geodésica en una cosmología dinámica, en cambio, [`geodesicas.py`](geodesicas.py) proyecta la trayectoria sobre una sección de referencia en $t_0$. La trayectoria se integra con la métrica dependiente del tiempo.

## Reproducir las escenas

Ejecutá desde la raíz del proyecto. Las opciones `save=True, show=False` guardan las salidas en `Plots/graficos/`. Las vistas de esta página están comprimidas para la web.

```python
from Plots.Embedding import comparacion, geodesicas

comparacion.hayward(save=True, show=False)
comparacion.flrw(ani=True, frames=96, save=True, show=False)
geodesicas.kerr_orbitas(ani=True, frames=168, save=True, show=False)
```

| Script | Otras escenas |
| --- | --- |
| [comparacion.py](comparacion.py) | `metricas()` compara Schwarzschild, Reissner–Nordström y Hayward. `kerr()` varía el spin. |
| [geodesicas.py](geodesicas.py) | `schwarzschild_orbitas()`, `schwarzschild_lensing()`, `rn_orbitas()`, `hayward_orbitas()` y `cosmologia("abierto")`. |
| [kerr.py](kerr.py) | `main(ani=True)` muestra una caída retrógrada y el arrastre de referencia. Las flechas representan $-g_{t\phi}/g_{\phi\phi}$ con longitud comprimida mediante raíz cúbica. |
| [_common.py](_common.py) | Construye la sección, normaliza las tangentes, instala eventos de corte y exporta PNG o MP4. |

El [trazado de rayos](../RayTracing/README.md) responde otra pregunta. Allí cada punto de la imagen corresponde a una dirección en la cámara y el color depende de la trayectoria de la luz.
