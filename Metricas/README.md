[RG](../README.md) / **Métricas** · [Tensores](../Tensores/README.md) · [Geodésicas](../Solver/README.md)

# Métricas del espacio-tiempo

Cada clase define las coordenadas `coords`, los parámetros `params` y el tensor $`g_{\mu\nu}`$. El elemento de línea $`ds^2=g_{\mu\nu}dx^\mu dx^\nu`$ fija los intervalos que miden los relojes y las reglas, y determina los conos de luz mediante $`ds^2=0`$. Usamos $`G=c=1`$.

## Minkowski

[Minkowski()](minkowski.py) usa coordenadas cartesianas $`(t,x,y,z)`$.

```math
ds^2=-dt^2+dx^2+dy^2+dz^2.
```

En el selector de lentes, `minkowski` construye `DeSitter(Lambda=0)`. Es la misma geometría en coordenadas esféricas, apropiadas para la cámara radial. En esas coordenadas pueden aparecer símbolos de Christoffel aunque la curvatura sea cero.

## Geometrías estáticas y esféricas

En $`(t,r,\theta,\phi)`$ definimos $`d\Omega^2=d\theta^2+\sin^2\theta\,d\phi^2`$. Cuatro clases comparten la forma

```math
ds^2=-f(r)\,dt^2+\frac{dr^2}{f(r)}+r^2d\Omega^2.
```

Una esfera de radio areal $`r`$ tiene área $`4\pi r^2`$. Para que un observador a coordenadas espaciales fijas sea temporal se requiere $`f(r)>0`$.

### [Schwarzschild(M)](schwarzschild.py)

```math
f(r)=1-\frac{2M}{r}.
```

Para $`M>0`$, el horizonte está en $`2M`$. La órbita circular de luz está en $`3M`$ y la órbita circular estable más interna de una partícula masiva, o ISCO, en $`6M`$. Son tres radios con significados distintos.

### [ReissnerNordstrom(M, Q)](reissner_nordstrom.py)

```math
f(r)=1-\frac{2M}{r}+\frac{Q^2}{r^2},
\qquad r_{\pm}=M\pm (M^2-Q^2)^{1/2}.
```

$`Q`$ parametriza la carga de la fuente. Con $`Q=0`$ recuperamos Schwarzschild. Si $`Q^2>M^2`$ desaparecen las raíces reales. El integrador geodésico describe partículas de prueba sin fuerza de Lorentz.

### [Hayward(M, ell)](hayward.py)

```math
f(r)=1-\frac{2Mr^2}{r^3+2M\ell^2}.
```

Para $`M>0`$ y $`\ell>0`$, cerca del centro $`f(r)\simeq1-r^2/\ell^2`$. A grandes radios se aproxima a Schwarzschild. El núcleo regular y la existencia de horizontes son propiedades diferentes. La raíz doble aparece al imponer $`f=f'=0`$, en $`\ell/M=4/(3\sqrt{3})`$.

Con $`M=1`$, tanto $`\ell=0.6`$ como $`\ell=1`$ tienen núcleo regular. Solo el primer caso tiene horizontes. La clave `hayward_regular` del trazador identifica el segundo caso. [Modelo de Hayward](https://arxiv.org/abs/gr-qc/0506126) · [Comparación de las superficies](../Plots/Embedding/README.md#el-centro-de-hayward).

### [DeSitter(Lambda)](de_sitter.py)

```math
f(r)=1-\frac{\Lambda r^2}{3}.
```

El signo de $`\Lambda`$ selecciona de Sitter, Minkowski o anti-de Sitter para valores positivos, nulos o negativos, respectivamente. En de Sitter, la carta estática que usa el código llega hasta el horizonte cosmológico $`r=\sqrt{3/\Lambda}`$. La cámara y el radio de escape deben quedar dentro de ese dominio.

## Kerr

[Kerr(M, a)](kerr.py) describe una fuente rotante en coordenadas de Boyer–Lindquist. El parámetro $`a=J/M`$ tiene dimensiones de longitud. En los renders se fija $`M=1`$, de modo que su valor numérico coincide con el spin adimensional $`J/M^2`$.

```math
\Sigma=r^2+a^2\cos^2\theta,\qquad \Delta=r^2-2Mr+a^2.
```

```math
ds^2=-\frac{\Delta}{\Sigma}(dt-a\sin^2\theta\,d\phi)^2+\frac{\Sigma}{\Delta}\,dr^2+\Sigma\,d\theta^2+\frac{\sin^2\theta}{\Sigma}\big[(r^2+a^2)d\phi-a\,dt\big]^2.
```

Al desarrollar los cuadrados se obtiene el término cruzado $`2g_{t\phi}\,dt\,d\phi`$. El factor dos aparece porque la matriz de la métrica es simétrica.

### El horizonte y la ergosfera

El horizonte exterior se obtiene de $`\Delta=0`$. El límite estático exterior, donde un observador a coordenadas espaciales fijas dejaría de tener una trayectoria temporal, se obtiene de $`g_{tt}=0`$. Sus radios son

```math
r_+=M+\sqrt{M^2-a^2},\qquad r_{\mathrm{est}}(\theta)=M+\sqrt{M^2-a^2\cos^2\theta}.
```

La **ergosfera** es la región entre ambas superficies. Allí el arrastre de referencia obliga a cualquier observador material a girar en el sentido del agujero negro. Todavía puede escapar si sigue una trayectoria adecuada. En los polos ambas superficies se tocan. En el ecuador el límite estático está en $`2M`$.

Para $`M=1`$ y $`a=0.9`$ el horizonte está en $`r_+\simeq1.436`$. Las [dos partículas en caída](../Plots/Embedding/README.md#kerr--arrastre-de-referencia) atraviesan la ergosfera ecuatorial antes de llegar al corte interior. [Matt Visser, *The Kerr spacetime*](https://arxiv.org/abs/0706.0622) desarrolla la distinción entre las dos superficies.

Con $`a=0`$ se recupera Schwarzschild. Esta coincidencia permite contrastar el [trazador específico de Kerr](../Solver/README.md#separación-en-kerr) con el esférico.

## FLRW

[FLRW(k=0, a=None)](FLRW.py) usa el tiempo cósmico y una coordenada radial comóvil.

```math
ds^2=-dt^2+a(t)^2\left(\frac{dr^2}{1-kr^2}+r^2d\Omega^2\right).
```

Aquí $`a(t)`$ es el factor de escala. Se puede pasar una constante, una función compatible con SymPy o `None` para conservar la función simbólica. Para integrar numéricamente hay que especificarla.

```python
import sympy as sp
from Metricas.FLRW import FLRW

universo = FLRW(k=0, a=lambda t: sp.exp(t/10))
print(universo.g[1, 1])  # exp(t/5)
```

### Expansión de un universo plano

La curvatura de cada sección espacial es $`k/a(t)^2`$. La expansión se mide con $`H=\dot a/a`$. En el ejemplo, $`k=0`$ y $`H=1/10`$. Dos observadores comóviles mantienen sus coordenadas mientras su distancia propia aumenta.

De Sitter admite una descripción con secciones espaciales planas y $`a(t)=e^{Ht}`$, con $`H^2=\Lambda/3`$. La clase `DeSitter` usa la carta estática y `FLRW` permite escribir esa otra descripción. Observar expansión por sí sola no determina el signo de $`\Lambda`$ ni la composición del universo. En RG se prescribe $`a(t)`$ directamente.

[Ver la expansión con las tres curvaturas espaciales](../Plots/Embedding/README.md#tres-universos-en-expansión)
