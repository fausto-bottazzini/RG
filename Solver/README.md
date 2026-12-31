[RG](../README.md) / **Solver** · [Tensores](../Tensores/README.md) · [Visualizador](../Visualizador/README.md)

# Motor de geodésicas

Una órbita necesita una sucesión de puntos. Para formar una imagen suele bastar con saber dónde termina cada rayo, con qué dirección y, si tocó el disco, cuándo lo hizo. El proyecto ofrece cuatro recorridos según la información que se quiera conservar.

| Problema | Entrada | Resultado |
| --- | --- | --- |
| Trayectoria individual | [`SolverGeodesica.resolver`](solver.py) | Historia completa de posiciones y tangentes en los pasos del integrador. |
| Haz de rayos con eventos | [`SolverRayTracing.resolver`](ray_tracing.py) | Estado final y diagnóstico por rayo. |
| Lente esférica, cámara estática radial | [`trazar_orbital`](../Visualizador/RayTracing/simetria.py) | Estados por píxel y datos compactos de los escapes. |
| Lente o disco de Kerr con $`M=1`$ | [`mapa_cielo` y `mapa_disco`](kerr.py) | Direcciones al cielo o coordenadas de emisión y corrimiento de frecuencia. |

## Una órbita de control

En Schwarzschild con $`M=1`$, una órbita circular ecuatorial de radio $`r=10`$ tiene $`\Omega=r^{-3/2}`$ y $`u^t=(1-3/r)^{-1/2}`$. Como $`u^\phi=\Omega u^t`$, una vuelta tarda $`2\pi/u^\phi`$ en tiempo propio.

```python
import numpy as np
from Metricas.schwarzschild import Schwarzschild
from Solver.invariantes import Condiciones, Invariantes
from Solver.solver import SolverGeodesica

m = Schwarzschild(M=1)
r = 10.
x = np.array([0., r, np.pi/2, 0.])
ut = 1 / np.sqrt(1 - 3/r)
u = np.array([ut, 0., 0., ut/r**1.5])
assert Condiciones(m).validar(x, u, tipo="timelike")["cumple"]

sol = SolverGeodesica(m).resolver(x, u, (0., 2*np.pi/u[3]), max_step=1.)
assert sol.success, sol.message
print("Variación máxima de r", np.max(np.abs(sol.y[1] - r)))
print("Vueltas", sol.y[3, -1] / (2*np.pi))
print("Error de la norma", Invariantes(m).errores(sol)["norma"]["max_absoluto"])
```

Para este ejemplo se espera una vuelta y un radio constante dentro del error numérico. `sol.t` contiene el parámetro de integración. El tiempo coordenado es `sol.y[0]`. Esta distinción importa al comparar dos partículas o al sincronizar el disco.

## Ecuaciones y condiciones iniciales

En cuatro dimensiones el estado es $`y=(x^0,x^1,x^2,x^3,u^0,u^1,u^2,u^3)`$. Para un parámetro afín $`\lambda`$,

```math
\frac{dx^\mu}{d\lambda}=u^\mu,\qquad
\frac{du^\mu}{d\lambda}=-\Gamma^\mu{}_{\alpha\beta}u^\alpha u^\beta.
```

[`geodesica.py`](geodesica.py) obtiene la conexión de la [capa tensorial](../Tensores/README.md), agrupa los términos simétricos y genera una función numérica con SymPy. [`solver.py`](solver.py) entrega el sistema a [`solve_ivp` de SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html). Por defecto usa DOP853, `rtol=1e-9` y `atol=1e-11`. Los eventos pueden detener la integración, por ejemplo al salir de la superficie que se quiere representar.

En [`invariantes.py`](invariantes.py), `Condiciones.normalizar` resuelve la ecuación cuadrática para una componente de $`u`$, por defecto la temporal. `signo` permite elegir la rama. Las normas objetivo son $`-1`$ para `timelike`, $`0`$ para `null` y $`+1`$ para `spacelike`.

### Qué conviene controlar

Con $`p_\mu=g_{\mu\nu}u^\nu`$, `Invariantes.trayectoria` y `errores` permiten seguir la norma y las cantidades asociadas a las simetrías disponibles.

- En una geometría estacionaria, $`E=-p_t`$. Con simetría axial, $`L_z=p_\phi`$. El índice 3 de Minkowski cartesiano corresponde a $`z`$ y mide momento lineal.
- En Kerr se evalúa además la constante de Carter, con $`\mu^2=-g(u,u)`$.

```math
Q=p_\theta^2+\cos^2\theta\left[a^2(\mu^2-E^2)+\frac{L_z^2}{\sin^2\theta}\right].
```

- En FLRW dinámico, la energía de un fotón medida por observadores comóviles cambia. El diagnóstico sigue $`a(t)E`$ para rayos nulos y excluye $`E`$ de la comparación de conservación.

Para magnitudes inicialmente nulas usá el error absoluto. Un valor `NaN` en Carter fuera de Kerr indica que ese diagnóstico no se aplica.

## Trazado general por lotes

[La cámara](../Visualizador/README.md#de-la-cámara-al-cielo) genera vectores nulos orientados hacia el pasado. La tétrada los lleva a coordenadas de la métrica. Cada fila de `y0` contiene una posición y una tangente.

1. [`rk45.py`](rk45.py) toma los coeficientes de [`scipy.integrate.RK45`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.RK45.html) y compila las etapas de Dormand–Prince 5(4) con Numba.
2. [`ray_tracing.py`](ray_tracing.py) procesa hasta `batch_max=3950` rayos por lote por defecto. Cada rayo tiene su propio paso. La diferencia entre los órdenes 5 y 4 se divide por una escala absoluta y relativa por componente y se toma el máximo.
3. En los pasos aceptados se buscan cruces. Para eventos de coordenada se interpola con los estados y derivadas de los extremos, se refina la raíz y se elige la primera intersección válida.
4. `RayTracingResult` guarda `estado`, `status`, `parametro`, `pasos_aceptados` y `pasos_rechazados`. El tamaño del lote limita el trabajo simultáneo. Los arreglos de entrada y salida siguen creciendo con el sensor.

| Estado | Interpretación |
| --- | --- |
| `STATUS_ESCAPE` | Se alcanzó el límite exterior. |
| `STATUS_HORIZON` | Se alcanzó el corte interior configurado, normalmente algo por fuera del horizonte. |
| `STATUS_DISK` | Se cruzó el plano de `DiskEvent` dentro del intervalo radial. |
| `STATUS_MAX_LAMBDA` o `STATUS_STEP_FAILURE` | El trazado quedó sin resolver. No corresponde asumir captura. |

## Reducción por simetría esférica

[`orbital.py`](orbital.py) requiere una métrica estática y diagonal en radio areal $`ds^2=-A(r)dt^2+B(r)dr^2+r^2d\Omega^2`$. Cada rayo no radial queda en un plano. Con $`u=1/r`$ y $`q=(E/L)^2`$,

```math
\begin{aligned}
\left(\frac{du}{d\phi}\right)^2 &= V(u)
= \frac{q}{A(1/u)B(1/u)}-\frac{u^2}{B(1/u)},\\
\frac{d^2u}{d\phi^2} &= \frac{1}{2}V'(u).
\end{aligned}
```

La segunda ecuación permite pasar por el punto de retorno sin elegir manualmente el signo de la raíz. Se usa punto medio modificado con 2, 4, 6 y 8 subpasos y extrapolación de órdenes 6 y 8. El rayo central se trata por separado.

[`simetria.py`](../Visualizador/RayTracing/simetria.py) agrupa las pendientes iguales del sensor y rota los resultados para reconstruir los píxeles. La cámara debe estar centrada y apuntar radialmente. `simetria=False` en [lensing.py](../Plots/RayTracing/lensing.py) permite comparar con el trazado general.

## Separación en Kerr

[`kerr.py`](kerr.py) usa la separación radial y angular en tiempo de Mino, con $`u=1/r`$ y $`z=\cos\theta`$. La cámara es estática y debe estar fuera de la ergosfera. En `mapa_cielo` las vistas ecuatoriales y polares permiten calcular media imagen y reconstruir el resto por reflexión o por media vuelta alrededor del eje. En una vista exactamente ecuatorial del disco se requiere altura par.

- **Cielo.** Se busca la raíz de retorno del potencial radial. El cambio $`u=p-x^2`$ regulariza la cuadratura cerca de esa raíz $`p`$. La integración radial usa Gauss–Legendre de 16 puntos. La parte angular evoluciona con series de Taylor de orden 16 en una representación vectorial regular en los polos.
- **Disco.** Se avanza en las variables radial y polar buscando entradas en ambas caras de la fotosfera. El algoritmo revisa cruces rasantes y acumula tiempo y azimut hasta el impacto. El [modelo de emisión](../Plots/RayTracing/README.md#disco-de-acreción) utiliza esos datos para todos los cuadros.

El tiempo de Mino es un parámetro de cálculo. El tiempo de emisión del disco se reconstruye en la coordenada $`t`$. La [separación en Kerr](https://arxiv.org/abs/0906.1420) motiva esta elección de variables.

## Pruebas de regresión

Con [pytest instalado](../README.md#validación-física-y-numérica), ejecutá `python -m pytest -q Tests/test_raytracing.py` desde la raíz. Las [pruebas de ray tracing](../Tests/test_raytracing.py) comparan la clasificación de cada rayo, las direcciones de escape y los impactos con una [referencia numérica](../Benchmarks/referencia.json) de 16 × 12 píxeles. Los [casos](../Benchmarks/casos.py) incluyen espacio plano, Schwarzschild, Reissner–Nordström, Hayward regular y Kerr con y sin disco.

También se comprueban la sombra de Schwarzschild, el paso por el centro regular de Hayward y el límite de Kerr con giro nulo. Para Kerr se comparan los mapas especializados con la integración general a 77° y 90°. El disco tiene espesor cero en esta prueba para que ambos métodos detecten el mismo cruce ecuatorial.

## Rendimiento

El [benchmark](../Benchmarks/raytracing.py) mide la mediana de varias ejecuciones después de una pasada inicial de compilación. Los tiempos excluyen la composición de imágenes y la codificación de video. La opción `--memoria` mide por separado el pico de asignaciones adicionales que observa `tracemalloc` con los buffers ya inicializados. El consumo total del proceso puede ser mayor.

```bash
python -m Benchmarks.raytracing --repeticiones 3
python -m Benchmarks.raytracing --caso cielo_kerr --caso disco_kerr --sensor 320 180 --memoria
```

El sensor predeterminado de 16 × 12 sirve para una comprobación rápida. Para estudiar el procesamiento por lotes del trazador general, usá por ejemplo `--caso schwarzschild --sensor 96 64`. Elegí dimensiones pares. Para comparar cambios en el mismo equipo, guardá una medición con `--guardar tiempos.json` y repetí el comando con `--referencia tiempos.json` en su lugar. Mantené los mismos casos, resolución y carga del sistema.
