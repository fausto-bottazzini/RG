[RG](../README.md) / **Tensores** · [Métricas](../Metricas/README.md) · [Motor numérico](../Solver/README.md)

# Del elemento de línea a la curvatura

Para integrar una geodésica basta con conocer la conexión. Para estudiar la curvatura hay que dar un paso más y derivar esa conexión. [Metrica](metrica.py) calcula cada cantidad al pedirla, de modo que una órbita no exige construir todo el tensor de Riemann.

## Un ejemplo de vacío con curvatura

En Schwarzschild, fuera de la fuente, el tensor de Ricci se anula aunque hay fuerzas de marea. Se puede comprobar con una componente de Riemann y el escalar de curvatura. Usamos la masa entera `1` para mantener la aritmética simbólica exacta.

```python
import sympy as sp
from Metricas.schwarzschild import Schwarzschild

m = Schwarzschild(M=1)
print(m.coords)
print(sp.simplify(m.christoffel()[1, 0, 0]))
print(sp.simplify(m.riemann()[1, 0, 1, 0]))
print(sp.simplify(m.escalar_curvatura()))
```

Al simplificar cada componente se obtiene

```math
\begin{aligned}
\Gamma^r_{tt} &= \frac{r-2}{r^3},\\
R^r{}_{trt} &= -\frac{2(r-2)}{r^4},\\
R &= 0.
\end{aligned}
```

La última contracción pierde información sobre la curvatura del espacio-tiempo.

## Qué calcula cada archivo

### Componentes, índices y derivadas

[`tensor.py`](tensor.py) guarda componentes por tuplas de índices. Una entrada ausente vale cero. `select({0: 1})` recorre las entradas almacenadas cuyo primer índice vale 1. La posición covariante o contravariante de cada índice depende de la definición del objeto. El contenedor no sube ni baja índices por sí solo.

[`metrica.py`](metrica.py) expone `g` y `g_inv`. Si la subclase no aporta la inversa analítica, invierte la matriz con SymPy. [`derivadas.py`](derivadas.py) coloca el índice de derivación al final.

```math
\text{dg}[i,j,k]=\partial_k g_{ij},\qquad
\text{dGamma}[i,j,k,l]=\partial_l\Gamma^i{}_{jk}.
```

### Conexión de Levi-Civita

[`christoffel.py`](christoffel.py) usa la simetría de los dos índices inferiores y evalúa

```math
\Gamma^\rho{}_{\mu\nu}=\frac{1}{2} g^{\rho\sigma}
(\partial_\mu g_{\sigma\nu}+\partial_\nu g_{\sigma\mu}-\partial_\sigma g_{\mu\nu}).
```

Los símbolos dependen de las coordenadas. Por ejemplo, en el espacio plano en coordenadas esféricas, $`\Gamma^r_{\theta\theta}=-r`$.

### Convención de curvatura

[`Riemann.py`](Riemann.py) arma las combinaciones candidatas a partir de derivadas y productos de símbolos. Calcula una mitad de los pares finales y completa la otra por antisimetría.

```math
R^\rho{}_{\sigma\mu\nu}=\partial_\mu\Gamma^\rho{}_{\nu\sigma}-\partial_\nu\Gamma^\rho{}_{\mu\sigma}+\Gamma^\rho{}_{\mu\lambda}\Gamma^\lambda{}_{\nu\sigma}-\Gamma^\rho{}_{\nu\lambda}\Gamma^\lambda{}_{\mu\sigma}.
```

[`ricci.py`](ricci.py) contrae los índices primero y tercero. [`escalar.py`](escalar.py) toma la traza con la métrica inversa.

```math
R_{\sigma\nu}=R^\rho{}_{\sigma\rho\nu},\qquad
R=g^{\sigma\nu}R_{\sigma\nu}.
```

### Operaciones auxiliares

- [`operaciones.py`](operaciones.py) implementa suma, multiplicación por escalar, producto tensorial y contracción. También construye la tétrada ortonormal del observador y transforma vectores locales a la base coordenada.
- [`simplificacion.py`](simplificacion.py) aplica `simplify`, `factor` o `together` por componente. Una expresión almacenada puede reducirse a cero después de simplificar.
- [`cache.py`](cache.py) identifica la geometría por la matriz, las coordenadas y los parámetros. Conserva los objetos simbólicos en RAM y en archivos `.pkl`. Las funciones numéricas compiladas con `lambdify` se reutilizan en memoria.

### Cuándo conviene simplificar

En tensores con muchas componentes, como Riemann en Kerr, simplificar todas las expresiones después de cada operación puede llevar más tiempo que calcularlas. Por eso RG conserva los resultados intermedios y deja la simplificación a criterio de quien los usa. Para comprobar una identidad suele bastar con simplificar la diferencia entre dos expresiones o una única componente, como en el ejemplo de Schwarzschild.

La [guía de SymPy](https://docs.sympy.org/latest/tutorials/intro-tutorial/simplification.html) explica cuándo conviene pedir una transformación concreta, por ejemplo `factor` o `together`, en lugar de hacer una búsqueda general con `simplify`.

## Evaluación numérica

```python
import numpy as np
from Metricas.schwarzschild import Schwarzschild

m = Schwarzschild(M=1)
g = m.numeric("metric")
x = (0., 10., np.pi/2, 0.)
print(g.evaluar_componente((0, 0), *x))  # -0.8
print(g.evaluar(*x))                    # diccionario por índices
```

`numeric` acepta `metric`, `inverse_metric`, `derivadas`, `christoffel`, `derivadas_christoffel`, `riemann` y `ricci`. Para cambiar de parámetros conviene construir otra instancia. Si se modifica una fórmula del cálculo simbólico, `m.borrar_cache_disco()` permite invalidar los resultados persistentes de esa métrica. La ubicación se elige en [config.py](../config.py).
