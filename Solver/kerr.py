"""Trazado de geodésicas nulas de Kerr por separación en tiempo de Mino, con M = 1.

La variable radial es u = 1/r y la polar es z = cos(theta). Para el cielo se
integra hasta el escape. Para el disco se localiza además la primera entrada
en la fotosfera y se calcula el corrimiento de frecuencia.
"""

import numpy as np
from numba import njit, prange

_NODOS, _PESOS = np.polynomial.legendre.leggauss(16)
_ORDEN = 16


## Movimiento radial y angular

@njit
def _retorno(u0, limite, e2, b, k, d):
    """Busca el primer retorno radial por bisección y devuelve cero si no hay retorno exterior.

    El primer mínimo de P(u) = E² + b u² + 2 k u³ - d u⁴ acota la raíz accesible
    desde la cámara. P es el cuadrado de la derivada de u en tiempo de Mino.
    """
    disc = 9*k*k + 8*b*d
    if b >= 0 or disc <= 0:
        return 0.
    hi = min(limite, -2*b/(3*k + np.sqrt(disc)))
    if hi <= u0 or e2 + hi*hi*(b + hi*(2*k - d*hi)) >= 0:
        return 0.
    lo = u0
    for _ in range(54):
        u = .5*(lo + hi)
        if e2 + u*u*(b + u*(2*k - d*u)) > 0:
            lo = u
        else:
            hi = u
    return .5*(lo + hi)


@njit
def _giro(u, a, E, L):
    """Evalúa la contribución radial al cambio de azimut por unidad de tiempo de Mino."""
    return a*u*(2*E - a*L*u)/(1 - 2*u + a*a*u*u)


@njit
def _tramo(u, p, a, E, L, b, k, d):
    """Integra el tiempo de Mino y el giro radial entre u y el retorno p.

    La sustitución u = p - x² y la factorización de P(p - x²)/x² evitan
    restar términos casi iguales al aproximarse al punto de retorno.
    """
    c0 = -2*p*(b + p*(3*k - 2*d*p))
    c1 = b + 6*p*(k - d*p)
    c2 = 4*d*p - 2*k
    if c0 <= 0 or u >= p:
        return np.nan, np.nan
    fin = np.sqrt(p-u)
    x0 = 0.
    x1 = min(fin, np.sqrt(c0/max(abs(c1), 1.e-30)))
    x1 = min(x1, np.sqrt(1/(1+np.sqrt(1-a*a)) - p))  # Refina la cuadratura si el retorno está cerca del horizonte.
    if not x1 > 0:
        return np.nan, np.nan
    tiempo = giro = 0.
    while x0 < fin:
        ancho = x1-x0
        for j in range(len(_NODOS)):
            x = x0 + .5*ancho*(1 + _NODOS[j])
            y = x*x
            peso = ancho*_PESOS[j]/np.sqrt(c0 + y*(c1 + y*(c2 - d*y)))
            tiempo += peso
            giro += peso*_giro(p-y, a, E, L)
        x0, x1 = x1, min(fin, 2*x1)
    return tiempo, giro


@njit
def _angular(t, s, c, pt, l, j2, A, serie):
    """Propaga la dirección polar y su derivada durante un tiempo de Mino t.

    Se usa n = (sin(theta) cos(psi), sin(theta) sin(psi), cos(theta)), con
    psi' = L/sin²(theta). La ecuación n'' = -(J² + 2 A z²)n + A z e_z
    es regular en los polos. El giro radial se agrega al final.
    """
    pasos = max(1, int(np.ceil(t*np.sqrt(j2+4*A)/.55)))
    h = t/pasos
    x, y, z = s, 0., c
    vx, vy, vz = c*pt, l, -s*pt
    X, Y, Z, F = serie
    for _ in range(pasos):
        X[0], Y[0], Z[0] = x, y, z
        X[1], Y[1], Z[1] = vx, vy, vz
        for i in range(_ORDEN-1):  # Los productos de series se calculan por convolución.
            zz = 0.
            for m in range(i+1):
                zz += Z[m]*Z[i-m]
            F[i] = -2*A*zz
            if i == 0:
                F[i] -= j2
            sx, sy, sz = 0., 0., A*Z[i]
            for m in range(i+1):
                sx += F[m]*X[i-m]
                sy += F[m]*Y[i-m]
                sz += F[m]*Z[i-m]
            f = 1./((i+1)*(i+2))
            X[i+2], Y[i+2], Z[i+2] = sx*f, sy*f, sz*f
        x, y, z = X[_ORDEN], Y[_ORDEN], Z[_ORDEN]
        vx = vy = vz = 0.
        for i in range(_ORDEN-1, -1, -1):
            vx, vy, vz = h*vx + x, h*vy + y, h*vz + z
            x, y, z = h*x + X[i], h*y + Y[i], h*z + Z[i]
    return x, y, z, vx, vy, vz


## Rayos de la cámara y mapa del cielo

@njit
def _constantes(a, s, c, r, dx, dy):
    """Obtiene las constantes de movimiento y los coeficientes radiales de un píxel.

    La cámara es estática y el rayo se integra hacia el pasado. La variable l
    representa L_z/sin(theta) y se calcula directamente en la tétrada.
    """
    sigma = r*r + a*a*c*c
    delta = r*r - 2*r + a*a
    E = -np.sqrt(1 - 2*r/sigma)
    escala = 1/np.sqrt(1 + dx*dx + dy*dy)
    pt = np.sqrt(sigma)*dy*escala
    l = -(2*a*r*s/sigma + np.sqrt(delta)*dx*escala)/E
    L = l*s
    A = (a*E)**2
    j2 = pt*pt + l*l - A*c*c
    k = pt*pt + (l-a*E*s)**2
    b, d = A-j2, a*a*(j2-L*L)
    return E, pt, l, L, A, j2, k, b, d


@njit
def _rayo(a, s, c, r, u, dx, dy, serie):
    """Devuelve la dirección de escape en los ejes del cielo o el vector nulo para captura."""
    E, pt, l, L, A, j2, k, b, d = _constantes(a, s, c, r, dx, dy)
    limite = 1/(1 + np.sqrt(1-a*a) + 1.e-3)
    p = _retorno(1/r, limite, E*E, b, k, d)
    if p == 0.:
        return 0., 0., 0.
    t1, g1 = _tramo(1/r, p, a, E, L, b, k, d)
    t2, g2 = _tramo(u, p, a, E, L, b, k, d)
    if not np.isfinite(t1+t2+g1+g2):
        return np.nan, np.nan, np.nan
    x, y, z, vx, vy, vz = _angular(t1+t2, s, c, pt, l, j2, A, serie)
    vr = np.sqrt(E*E + u*u*(b + u*(2*k-d*u)))  # Dirección a radio finito, como en el trazador general.
    giro = _giro(u, a, E, L)
    X = vr*x + u*(vx - giro*y)
    Y = vr*y + u*(vy + giro*x)
    Z = vr*z + u*vz
    norma = np.sqrt(X*X + Y*Y + Z*Z)
    co, si = np.cos(g1+g2), np.sin(g1+g2)
    return (co*X-si*Y)/norma, -Z/norma, (si*X+co*Y)/norma


@njit(parallel=True, cache=True)
def _trazar(a, s, c, r, u, xs, ys, mapa):
    """Calcula en paralelo las filas solicitadas y reutiliza las series dentro de cada fila."""
    for i in prange(len(ys)):
        serie = np.empty((4, _ORDEN+1))
        for j in range(len(xs)):
            x, y, z = _rayo(a, s, c, r, u, xs[j], ys[i], serie)
            mapa[i, j, 0], mapa[i, j, 1], mapa[i, j, 2] = x, y, z


def _sensor(a, inclinacion, resolucion, radio, fov, r_max):
    """Valida la cámara y obtiene el seno y coseno de su inclinación y las pendientes del sensor."""
    if len(resolucion) != 2 or any(not isinstance(n, (int, np.integer)) or n < 2 for n in resolucion):
        raise ValueError("Se requiere una resolución entera de al menos 2 × 2.")
    if not -1 < a < 1 or not 0 <= inclinacion <= 180 or not 0 < fov < 180:
        raise ValueError("Revisá el spin, la inclinación y el campo visual.")
    if not 1 + np.sqrt(1-a*a) + 1.e-3 < radio < r_max < np.inf:
        raise ValueError("Revisá el radio de la cámara y el de escape.")
    theta = np.deg2rad(inclinacion)
    s = 0. if inclinacion in (0, 180) else np.sin(theta)
    c = 0. if inclinacion == 90 else np.cos(theta)
    if radio*radio + (a*c)**2 <= 2*radio:
        raise ValueError("La cámara estática debe quedar fuera de la ergosfera.")

    ancho, alto = resolucion  # Mismo muestreo que la cámara, con las filas invertidas.
    h = np.tan(np.deg2rad(fov)/2)
    w = (ancho/alto)*h
    xs = np.linspace(-w, w, ancho)
    ys = np.linspace(-h, h, alto)
    return s, c, xs, ys


def mapa_cielo(a, inclinacion, resolucion, *, radio=35., fov=57., r_max=1000.):
    """Calcula un mapa de direcciones de forma (alto, ancho, 3) para el cielo de Kerr.

    resolucion se da como (ancho, alto). inclinacion y fov se expresan en grados.
    Cada píxel contiene (vx, -vz, vy) al llegar a r_max o ceros si hay captura.
    En el ecuador y en los polos basta con integrar la mitad de las filas.
    """
    s, c, xs, ys = _sensor(a, inclinacion, resolucion, radio, fov, r_max)
    ancho, alto = resolucion
    mapa = np.empty((alto, ancho, 3), dtype=np.float32)
    filas = (alto+1)//2 if s == 0 or c == 0 else alto
    _trazar(float(a), s, c, float(radio), 1./r_max, xs, ys[:filas], mapa)

    if c == 0:  # Cámara ecuatorial. Reflexión respecto del plano ecuatorial.
        mapa[filas:] = mapa[:alto//2][::-1]
        mapa[filas:, :, 1] *= -1
    elif s == 0:  # Cámara polar. Media vuelta alrededor del eje de giro.
        mapa[filas:] = mapa[:alto//2][::-1, ::-1]
        mapa[filas:, :, ::2] *= -1

    if not np.isfinite(mapa).all():
        raise RuntimeError("Hay rayos sin resolver. Se conserva el mapa anterior.")
    return mapa


## Propagación hasta la fotosfera

@njit
def _serie_cubica(x, v, b, c, d, X, X2):
    """Series de X y X² para X'' = b X + c X² + d X³ en tiempo de Mino."""
    X[0], X[1] = x, v
    for i in range(_ORDEN-1):
        cuadrado = 0.
        for j in range(i+1):
            cuadrado += X[j]*X[i-j]
        X2[i] = cuadrado
        cubo = 0.
        for j in range(i+1):
            cubo += X[j]*X2[i-j]
        X[i+2] = (b*X[i]+c*cuadrado+d*cubo)/((i+1)*(i+2))


@njit
def _evaluar(X, h):
    """Evalúa una serie de Taylor y su derivada en h mediante el esquema de Horner."""
    x, v = X[-1], 0.
    for i in range(_ORDEN-1, -1, -1):
        v, x = h*v+x, h*x+X[i]
    return x, v


_X_DISCO, _W_DISCO = np.polynomial.legendre.leggauss(8)


@njit
def _integrales(U, Z2, h, a, E, L):
    """Integra los incrementos de tiempo coordenado y azimut radial en un paso h.

    La parte angular de phi se integra en _angular. El tiempo usa la suma de
    E(r² + a²z²) y 2r[E(r² + a²) - aL]/Delta en tiempo de Mino.
    """
    tiempo = giro = 0.
    for j in range(len(_X_DISCO)):
        u, _ = _evaluar(U, .5*h*(1+_X_DISCO[j]))
        peso = .5*h*_W_DISCO[j]
        delta = 1-2*u+a*a*u*u
        tiempo += peso*(E/(u*u) + 2*(E+(a*a*E-a*L)*u*u)/(u*delta))
        giro += peso*_giro(u, a, E, L)
    polar = 0.
    for j in range(_ORDEN-2, -1, -1):
        polar = h*polar + Z2[j]/(j+1)
    return tiempo + E*a*a*h*polar, giro


@njit
def _altura(u, rin, q, escala):
    """Devuelve H/r y su derivada respecto de u para el perfil de la fotosfera.

    La altura es proporcional a (1 - sqrt(rin/r))(1 - r/rout). Su prolongación
    con signo fuera del disco permite localizar las raíces de ambas caras.
    """
    x = rin*u
    raiz = np.sqrt(max(x, 1.e-30))
    altura = escala*(x-q)*(1-raiz)
    pendiente = escala*rin*(1-raiz-(x-q)/(2*raiz))
    return altura, pendiente


@njit
def _entrada(U, Z, h, cara, f0, f1, d0, d1, rin, q, escala):
    """Busca una entrada por la cara indicada y devuelve infinito si no hay impacto.

    Se comprueban también los extremos interiores del paso para detectar rayos
    rasantes que entran y salen sin cambiar el signo entre los extremos.
    """
    lo, hi = 0., h
    if not (f0 > 0. and f1 <= 0.):
        minimo = f0 > 0. and f1 > 0. and d0 < 0. < d1
        maximo = f0 <= 0. and f1 <= 0. and d0 > 0. > d1
        if not (minimo or maximo):
            return np.inf
        if min(abs(f0), abs(f1)) > 2*h*max(abs(d0), abs(d1)):  # Descarta extremos alejados de la superficie.
            return np.inf
        izq, der = 0., h
        for _ in range(22):
            t = .5*(izq+der)
            ut, vt = _evaluar(U, t)
            zt, wt = _evaluar(Z, t)
            altura, pendiente = _altura(ut, rin, q, escala)
            if (cara*wt-pendiente*vt < 0) == minimo:
                izq = t
            else:
                der = t
        valor = cara*zt-altura
        if minimo:
            hi, f1 = t, valor
        else:
            lo, f0 = t, valor
        if not (f0 > 0. and f1 <= 0.):
            return np.inf

    t = lo+(hi-lo)*f0/(f0-f1)
    for _ in range(45):
        ut, vt = _evaluar(U, t)
        zt, wt = _evaluar(Z, t)
        altura, pendiente = _altura(ut, rin, q, escala)
        valor = cara*zt-altura
        derivada = cara*wt-pendiente*vt
        if abs(valor) <= 1.e-13*abs(h*derivada) or hi-lo <= 1.e-13*h:
            break
        if valor > 0:
            lo = t
        else:
            hi = t
        nuevo = t-valor/derivada if derivada else lo
        t = nuevo if lo < nuevo < hi else .5*(lo+hi)
    return t if q <= rin*ut <= 1. else np.inf


## Impactos y mapa del disco

@njit
def _impacto(a, s, c, r, dx, dy, rin, rout, serie, saltar, escala):
    """Integra u y z hasta la entrada en el disco y devuelve (t, r, phi, g).

    Con saltar=True se omite la primera entrada. Para una fotosfera de espesor
    finito se aproxima la rotación por la kepleriana al mismo r y se normaliza
    la cuadrivelocidad del emisor en la latitud real del impacto.
    """
    E, pt, l, L, A, j2, k, b, d = _constantes(a, s, c, r, dx, dy)
    vacio = (0., 0., 0., 0.)
    if escala == 0. and pt*pt + c*c*(l*l-A) <= 0:  # Q no positiva excluye cruces transversales del ecuador.
        return vacio
    u = 1/r
    v = np.sqrt(max(0., E*E+u*u*(b+u*(2*k-d*u))))
    z, vz = c, -s*pt
    uh = 1/(1+np.sqrt(1-a*a))
    limite = 1/(1/uh + .001)
    p = _retorno(u, limite, E*E, b, k, d)
    if p and p < 1/rout:
        return vacio
    q = rin/rout
    U, U2, Z, Z2 = serie
    lam = tiempo = giro = 0.
    paso = .5/np.sqrt(max(4., j2+4*A))
    for _ in range(512):
        h = min(paso, u/(abs(v)+1.e-15), .6*(uh-u)/(abs(v)+1.e-15))  # Acota el paso cerca del horizonte.
        _serie_cubica(u, v, b, 3*k, -2*d, U, U2)
        _serie_cubica(z, vz, b, 0., -2*A, Z, Z2)
        un, vn = _evaluar(U, h)
        zn, vzn = _evaluar(Z, h)
        if not ((max(u, un) < 1/rout and v*vn >= 0) or min(u, un) > 1/rin):
            alt0, dh0 = _altura(u, rin, q, escala)  # Se buscan entradas en ambas caras.
            alt1, dh1 = _altura(un, rin, q, escala)
            arriba = _entrada(U, Z, h, 1., z-alt0, zn-alt1, vz-dh0*v, vzn-dh1*vn, rin, q, escala)
            abajo = _entrada(U, Z, h, -1., -z-alt0, -zn-alt1, -vz-dh0*v, -vzn-dh1*vn, rin, q, escala)
            t = min(arriba, abajo)
            if saltar and t <= h:
                saltar = False
                t = max(arriba, abajo)
            if t <= h:
                ui, _ = _evaluar(U, t)
                zi, _ = _evaluar(Z, t)
                dt, dg = _integrales(U, Z2, t, a, E, L)
                x, y, _, _, _, _ = _angular(lam+t, s, c, pt, l, j2, A, serie)
                phi = np.arctan2(y, x) + giro + dg
                ri = 1/ui
                omega = 1/(ri**1.5+a)  # Rotación kepleriana aproximada en la fotosfera.
                seno2 = 1-zi*zi
                sigma = ri*ri + (a*zi)**2
                inv_ut = np.sqrt(1 - (ri*ri+a*a)*seno2*omega**2 - 2*ri/sigma*(1-a*omega*seno2)**2)
                g = inv_ut/(-E + omega*L)
                return tiempo+dt, ri, phi, g
        if (vn < 0 and un < 1/rout) or (p == 0. and un >= min(1/rin, limite)):
            return vacio
        dt, dg = _integrales(U, Z2, h, a, E, L)
        lam += h
        tiempo += dt
        giro += dg
        u, v, z, vz = un, vn, zn, vzn
    return np.nan, np.nan, np.nan, np.nan


@njit(parallel=True, cache=True)
def _trazar_disco(a, s, c, r, u, xs, ys, rin, rout, ids, mapa, escala):
    """Calcula en paralelo los impactos y completa con el cielo los rayos que no tocan el disco."""
    segundo = len(ids) > 0
    for i in prange(len(mapa)):
        serie = np.empty((4, _ORDEN+1))
        pixel = ids[i] if segundo else np.int64(i)
        dx, dy = xs[pixel % len(xs)], ys[pixel // len(xs)]
        t, ri, phi, g = _impacto(a, s, c, r, dx, dy, rin, rout, serie, segundo, escala)
        if g == 0.:
            t, ri, phi = _rayo(a, s, c, r, u, dx, dy, serie)
        mapa[i, 0], mapa[i, 1] = t, ri
        mapa[i, 2], mapa[i, 3] = phi, g


def mapa_disco(a, inclinacion, resolucion, *, radio=35., fov=33., r_max=1000.,
               r_in, r_out, segundo_cruce=None, espesor=0.):
    """Calcula el primer impacto en el disco o el fondo detrás de los píxeles indicados.

    espesor es el máximo H/r. Cero recupera el disco ecuatorial. La resolución
    se da como (ancho, alto) y la cámara usa ángulos en grados.

    El mapa tiene forma (alto, ancho, 4). Con segundo_cruce se reciben índices
    planos y se devuelve una fila por índice. Cada fila contiene (t, r, phi, g)
    para un impacto, (vx, -vz, vy, 0) para un escape o ceros para una captura.
    g es la frecuencia observada dividida por la frecuencia emitida.
    """
    s, c, xs, ys = _sensor(a, inclinacion, resolucion, radio, fov, r_max)
    if not 1 + np.sqrt(1-a*a) + .001 < r_in < r_out < radio:
        raise ValueError("Revisá los radios del disco y la cámara.")
    if c == 0. and len(ys) % 2:
        raise ValueError("A 90° usá altura par para evitar rayos contenidos en el disco.")
    if not 0 <= espesor <= 0.3:
        raise ValueError("El espesor debe estar entre 0 y 0.3.")
    q = r_in/r_out
    raiz = (1+np.sqrt(1+3*q))/3
    escala = espesor/((raiz**2-q)*(1-raiz))
    if segundo_cruce is None:
        ids = np.empty(0, dtype=np.int64)
        forma = (len(ys), len(xs), 4)
    else:
        ids = np.ascontiguousarray(segundo_cruce, dtype=np.int64)
        if ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= len(xs)*len(ys)):
            raise ValueError("Índices de segundo cruce inválidos.")
        forma = (len(ids), 4)
    mapa = np.empty(forma, dtype=np.float64)
    datos = mapa.reshape(-1, 4)
    _trazar_disco(float(a), s, c, float(radio), 1./r_max, xs, ys, float(r_in), float(r_out), ids, datos, float(escala))
    if not np.isfinite(mapa).all() or np.any(datos[:, 3] < 0):
        raise RuntimeError("Hay rayos sin resolver o frecuencias inválidas.")
    return mapa
