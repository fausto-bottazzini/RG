[RG](../README.md) / **Métricas** · [Tensores](../Tensores/README.md) · [Geodésicas](../Solver/README.md)

# Métricas del espacio-tiempo

Cada clase define las coordenadas `coords`, los parámetros `params` y el tensor $g_{\mu\nu}$. El elemento de línea $ds^2=g_{\mu\nu}dx^\mu dx^\nu$ fija los intervalos que miden los relojes y las reglas, y determina los conos de luz mediante $ds^2=0$. Usamos $G=c=1$.

## Minkowski

[Minkowski()](minkowski.py) usa coordenadas cartesianas $(t,x,y,z)$.

$$
ds^2=-dt^2+dx^2+dy^2+dz^2.
$$

En el selector de lentes, `minkowski` construye `DeSitter(Lambda=0)`. Es la misma geometría en coordenadas esféricas, apropiadas para la cámara radial. En esas coordenadas pueden aparecer símbolos de Christoffel aunque la curvatura sea cero.

## Geometrías estáticas y esféricas

En $(t,r,\theta,\phi)$ definimos $d\Omega^2=d\theta^2+\sin^2\theta\,d\phi^2$. Cuatro clases comparten la forma

$$
ds^2=-f(r)\,dt^2+\frac{dr^2}{f(r)}+r^2d\Omega^2.
$$

Una esfera de radio areal $r$ tiene área $4\pi r^2$. Para que un observador a coordenadas espaciales fijas sea temporal se requiere $f(r)>0$.

### [Schwarzschild(M)](schwarzschild.py)

$$
f(r)=1-\frac{2M}{r}.
$$

Para $M>0$, el horizonte está en $2M$. La órbita circular de luz está en $3M$ y la órbita circular estable más interna de una partícula masiva, o ISCO, en $6M$. Son tres radios con significados distintos.

### [ReissnerNordstrom(M, Q)](reissner_nordstrom.py)

$$
f(r)=1-\frac{2M}{r}+\frac{Q^2}{r^2},
\qquad r_\pm=M\pm\sqrt{M^2-Q^2}.
$$

$Q$ parametriza la carga de la fuente. Con $Q=0$ recuperamos Schwarzschild. Si $Q^2>M^2$ desaparecen las raíces reales. El integrador geodésico describe partículas de prueba sin fuerza de Lorentz.

### [Hayward(M, ell)](hayward.py)

$$
f(r)=1-\frac{2Mr^2}{r^3+2M\ell^2}.
$$

Para $M>0$ y $\ell>0$, cerca del centro $f(r)\simeq1-r^2/\ell^2$. A grandes radios se aproxima a Schwarzschild. El núcleo regular y la existencia de horizontes son propiedades diferentes. La raíz doble aparece al imponer $f=f'=0$, en $\ell/M=4/(3\sqrt{3})$.

Con $M=1$, tanto $\ell=0.6$ como $\ell=1$ tienen núcleo regular. Solo el primer caso tiene horizontes. La clave `hayward_regular` del trazador identifica el segundo caso. [Modelo de Hayward](https://arxiv.org/abs/gr-qc/0506126) · [Comparación de las superficies](../Plots/Embedding/README.md#el-centro-de-hayward).

### [DeSitter(Lambda)](de_sitter.py)

$$
f(r)=1-\frac{\Lambda r^2}{3}.
$$

El signo de $\Lambda$ selecciona de Sitter, Minkowski o anti-de Sitter para valores positivos, nulos o negativos, respectivamente. En de Sitter, la carta estática que usa el código llega hasta el horizonte cosmológico $r=\sqrt{3/\Lambda}$. La cámara y el radio de escape deben quedar dentro de ese dominio.

## Kerr

[Kerr(M, a)](kerr.py) describe una fuente rotante en coordenadas de Boyer–Lindquist. El parámetro $a=J/M$ tiene dimensiones de longitud. En los renders se fija $M=1$, de modo que su valor numérico coincide con el spin adimensional $J/M^2$.

$$
\Sigma=r^2+a^2\cos^2\theta,\qquad \Delta=r^2-2Mr+a^2.
$$

$$
\begin{aligned}
ds^2={}&-\left(1-\frac{2Mr}{\Sigma}\right)dt^2
-\frac{4Mar\sin^2\theta}{\Sigma}\,dt\,d\phi\\
&+\frac{\Sigma}{\Delta}dr^2+\Sigma\,d\theta^2\\
&+\left(r^2+a^2+\frac{2Mra^2\sin^2\theta}{\Sigma}\right)\sin^2\theta\,d\phi^2.
\end{aligned}
$$

El coeficiente de $dt\,d\phi$ es $2g_{t\phi}$ porque la matriz es simétrica. El horizonte exterior satisface $\Delta=0$, con $r_+=M+\sqrt{M^2-a^2}$. El límite estático satisface $g_{tt}=0$. Fuera del eje, para $a\ne0$, queda entre ambos una región donde ningún observador puede permanecer a coordenadas espaciales fijas.

Con $a=0$ se recupera Schwarzschild. Esta coincidencia permite contrastar el [trazador específico de Kerr](../Solver/README.md#separación-en-kerr) con el esférico.

## FLRW

[FLRW(k=0, a=None)](FLRW.py) usa el tiempo cósmico y una coordenada radial comóvil.

$$
ds^2=-dt^2+a(t)^2\left(\frac{dr^2}{1-kr^2}+r^2d\Omega^2\right).
$$

Aquí $a(t)$ es el factor de escala. Se puede pasar una constante, una función compatible con SymPy o `None` para conservar la función simbólica. Para integrar numéricamente hay que especificarla.

```python
import sympy as sp
from Metricas.FLRW import FLRW

universo = FLRW(k=0, a=lambda t: sp.exp(t/10))
print(universo.g[1, 1])  # exp(t/5)
```

### Expansión de un universo plano

La curvatura de cada sección espacial es $k/a(t)^2$. La expansión se mide con $H=\dot a/a$. En el ejemplo, $k=0$ y $H=1/10$. Dos observadores comóviles mantienen sus coordenadas mientras su distancia propia aumenta.

De Sitter admite una descripción con secciones espaciales planas y $a(t)=e^{Ht}$, con $H^2=\Lambda/3$. La clase `DeSitter` usa la carta estática y `FLRW` permite escribir esa otra descripción. Observar expansión por sí sola no determina el signo de $\Lambda$ ni la composición del universo. En RG se prescribe $a(t)$ directamente.

[Ver la expansión con las tres curvaturas espaciales](../Plots/Embedding/README.md#tres-universos-en-expansión)
