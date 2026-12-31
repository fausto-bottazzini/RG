"""Reducción de geodésicas nulas al plano orbital en métricas estáticas y esféricas.

El radio es areal y la variable independiente es el azimut. La integración
de u = 1/r permite seguir el rayo antes y después del periastro.
"""

from functools import lru_cache

import numpy as np
import sympy as sp
from numba import njit, prange

from Solver.ray_tracing import EscapeEvent, HorizonEvent, STATUS_ESCAPE, STATUS_HORIZON


@lru_cache(maxsize=32)
def corte_interior(metrica, *, r0, r_max, r_stop=None):
    """Valida o elige un radio de corte dentro de la órbita de la cámara.

    Para las métricas del selector se buscan los ceros de -g_tt. Si el centro
    es regular y no hay horizonte interior se devuelve None.
    """
    if not 0 < r0 < r_max < np.inf or (r_stop is not None and not 0 < r_stop < r0):
        raise ValueError("Se requiere 0 < r_stop < r0 < r_max finito.")

    r = metrica.coords[1]
    f = -metrica.g[0, 0]
    numerador, _ = sp.together(f).as_numer_denom()
    if not numerador.is_polynomial(r) or numerador.free_symbols - {r}:
        if r_stop is not None:
            return r_stop
        raise ValueError("Indicá r_stop explícitamente para esta métrica.")
    raices = sp.Poly(numerador, r).to_exact().real_roots()
    horizontes = [float(x) for x in raices if x > 0]
    if any(r0 <= x <= r_max for x in horizontes):
        raise ValueError("Hay un horizonte entre R0 y R_MAX. Reducí los radios.")
    interior = max((x for x in horizontes if x < r0), default=None)
    if r_stop is not None:
        if interior is not None and r_stop <= interior:
            raise ValueError(f"El corte debe quedar por encima del horizonte en r={interior:g}.")
        return r_stop
    if interior is None:
        a = f.subs(r, 0)
        b = metrica.g[1, 1].subs(r, 0)
        if a.is_finite and a.is_positive and b.equals(1):  # El rayo central puede atravesar un origen regular.
            return None
        raise ValueError("El centro es singular. Indicá un r_stop positivo.")
    corte = interior + 1e-3 * metrica.params.get("M", 1.0)
    if corte >= r0:
        raise ValueError("La cámara está demasiado cerca del horizonte. Aumentá R0.")
    return corte


@lru_cache(maxsize=16)
def _compilar(f, u, q):
    """Compila la aceleración orbital y reutiliza el resultado para la misma expresión."""
    return njit(error_model="numpy")(sp.lambdify((u, q), f, "math", cse=True))

@lru_cache(maxsize=16)
def preparar_orbita(metrica):
    """Verifica la forma esférica y prepara los coeficientes métricos y la aceleración.

    Con ds² = -A dt² + B dr² + r² dΩ² y q = (E/L)², se usa la mitad de la
    derivada del potencial radial respecto de u para obtener d²u/dphi².
    """
    _, r, theta, _ = metrica.coords
    g = metrica.g
    A, B = -g[0, 0], g[1, 1]
    if (any(i != j for i, j in g.keys()) or not A or not B
            or (A.free_symbols | B.free_symbols) - {r}
            or sp.simplify(g[2, 2] - r**2) != 0
            or sp.simplify(g[3, 3] - r**2*sp.sin(theta)**2) != 0):
        raise ValueError("Se requiere una métrica estática y esférica en radio areal.")
    u, q = sp.symbols("u q", positive=True)
    ab = sp.simplify(A*B)  # Evita polos artificiales al derivar si A B = 1.
    potencial = q*sp.cancel(1/ab.subs(r, 1/u)) - u**2*sp.cancel(1/B.subs(r, 1/u))
    f = sp.factor_terms(sp.diff(potencial, u)/2)
    return sp.lambdify(r, (A, B), "math"), _compilar(f, u, q)

## Integración en el plano orbital

@njit
def _medio(f, u, v, q, h, n):
    """Avanza u y v = du/dphi con n subpasos de punto medio modificado."""
    d = h/n
    a, b = u + d*v, v + d*f(u, q)
    for _ in range(1, n):
        u, v, a, b = a, b, u + 2*d*b, v + 2*d*f(a, q)
    return (u+a+d*b)/2, (v+b+d*f(a, q))/2

@njit
def _paso(f, u, v, q, h):
    """Extrapola en (h/n)² y estima el error con las aproximaciones de órdenes seis y ocho."""
    a, b = _medio(f, u, v, q, h, 2)
    c, d = _medio(f, u, v, q, h, 4)
    e, g = _medio(f, u, v, q, h, 6)
    j, k = _medio(f, u, v, q, h, 8)
    a, b = (4*c-a)/3, (4*d-b)/3
    c, d = (9*e-4*c)/5, (9*g-4*d)/5
    e, g = (16*j-9*e)/7, (16*k-9*g)/7
    a, b = (9*c-a)/8, (9*d-b)/8
    c, d = (4*e-c)/3, (4*g-d)/3
    du, dv = (c-a)/15, (d-b)/15
    return c+du, d+dv, du, dv

@njit
def _rayo(f, u, v, q, interior, salida, rtol, atol, phi_max):
    """Integra una pendiente hasta la captura, el escape o el límite angular phi_max."""
    phi, h = 0., 0.05
    for _ in range(100000):
        h = min(h, 0.15, phi_max-phi)
        if v < 0.:
            h = min(h, (u-0.5*salida)/(-v))
        if h < 1.e-13:
            break
        a, b, du, dv = _paso(f, u, v, q, h)
        if not (np.isfinite(a) and np.isfinite(b)):
            h *= 0.25
            continue
        err = max(abs(du)/(atol+rtol*max(abs(u), abs(a))),
                  abs(dv)/(atol+rtol*max(abs(v), abs(b))))
        factor = min(3., max(0.2, 0.9*max(err, 1.e-20)**(-1/7)))
        if err > 1.:
            h *= factor
            continue
        if a >= interior:
            return STATUS_HORIZON, 0., 0.
        if v > 0. and b < 0. and u+h*v >= interior:  # Un máximo interior de u puede ocultar una captura.
            lo, hi = 0., h
            for _ in range(32):
                t = (lo+hi)/2
                ut, vt, _, _ = _paso(f, u, v, q, t)
                if ut >= interior:
                    return STATUS_HORIZON, 0., 0.
                if vt > 0.:
                    lo = t
                else:
                    hi = t
        if a <= salida:
            lo, hi = 0., h  # Se busca u = 1/r_max dentro del paso aceptado.
            t = h*(u-salida)/(u-a)
            for _ in range(48):
                ut, vt, _, _ = _paso(f, u, v, q, t)
                if abs(ut-salida) <= 1.e-14*salida or hi-lo < 1.e-14:
                    return STATUS_ESCAPE, phi+t, vt
                if ut > salida:
                    lo = t
                else:
                    hi = t
                nuevo = t - (ut-salida)/vt if vt else lo
                t = nuevo if lo < nuevo < hi else (lo+hi)/2
            break
        u, v, phi = a, b, phi+h
        h *= factor
    return -1, 0., 0.

@njit(parallel=True)
def _integrar(f, pendientes, r0, A0, B0, r_stop, r_max, rtol, atol, phi_max, posiciones):
    """Integra pendientes en paralelo y expresa los escapes en coordenadas del plano."""
    n = len(pendientes)
    estados = np.empty(n, dtype=np.int8)
    interior = 1/r_stop if r_stop else np.inf
    pos = np.zeros((n if posiciones else 0, 3))
    direc = np.zeros((n, 3))
    for i in prange(n):
        p = pendientes[i]
        if p == 0.:  # L=0. Sin superficie absorbente, atraviesa el centro regular.
            if r_stop:
                estados[i] = STATUS_HORIZON
            else:
                estados[i] = STATUS_ESCAPE
                direc[i, 0] = -1.
                if posiciones:
                    pos[i, 0] = -r_max
            continue
        v0 = 1/(r0*p*np.sqrt(B0))
        q = A0*(1+1/(p*p))/(r0*r0)
        estado, phi, v = _rayo(f, 1/r0, v0, q, interior, 1/r_max, rtol, atol, phi_max)
        estados[i] = estado
        if estado == STATUS_ESCAPE:
            c, s = np.cos(phi), np.sin(phi)
            if posiciones:
                pos[i, 0], pos[i, 1] = r_max*c, r_max*s
            u = 1/r_max  # La tangente polar es proporcional a (-v, u).
            norma = np.hypot(v, u)
            direc[i, 0], direc[i, 1] = (-v*c-u*s)/norma, (-v*s+u*c)/norma
    return estados, pos, direc

def coeficientes_estaticos(metrica, r):
    """Evalúa A = -g_tt y B = g_rr y exige que ambos sean positivos y finitos."""
    ab, _ = preparar_orbita(metrica)
    if not 0 < r < np.inf:
        raise ValueError("Se requiere un radio positivo y finito.")
    try:
        a, b = ab(float(r))
    except (ArithmeticError, ValueError) as exc:
        raise ValueError("El radio está fuera del dominio de la métrica.") from exc
    if not (0 < a < np.inf and 0 < b < np.inf):
        raise ValueError("La cámara y los dos cortes deben estar en la región estática.")
    return float(a), float(b)

def resolver_orbitas(metrica, r0, pendientes, *, eventos, posiciones=True, rtol=1e-11, atol=1e-13,
                     phi_max=20*np.pi):
    """Traza los rayos entrantes de un observador estático en r0.

    pendientes contiene las tangentes de los ángulos respecto de la radial
    entrante. Se requiere un evento de escape y, salvo para centros regulares,
    un corte interior. phi_max limita el recorrido en radianes.

    Devuelve estados, posiciones y direcciones en el orden de las pendientes.
    Con posiciones=False se omite el cálculo de los puntos de escape.
    """
    pendientes = np.asarray(pendientes, dtype=float)
    if pendientes.ndim != 1 or not np.all(np.isfinite(pendientes) & (pendientes >= 0)):
        raise ValueError("Se requiere un vector de pendientes finitas y no negativas.")
    eventos = tuple(eventos)
    tipos = {type(e) for e in eventos}
    if (tipos not in ({EscapeEvent}, {EscapeEvent, HorizonEvent})
            or len(tipos) != len(eventos) or any(e.radial_index != 1 for e in eventos)):
        raise ValueError("Se requiere un escape radial y, opcionalmente, un corte interior.")
    r_stop = next((e.r_stop for e in eventos if isinstance(e, HorizonEvent)), None)
    r_max = next(e.r_max for e in eventos if isinstance(e, EscapeEvent))
    corte = corte_interior(metrica, r0=r0, r_max=r_max, r_stop=r_stop)
    if r_stop is None and corte is not None:
        raise ValueError("Falta el HorizonEvent para esta métrica.")
    if not all(np.isfinite(x) and x > 0 for x in (rtol, atol, phi_max)):
        raise ValueError("Tolerancias y límite angular deben ser positivos y finitos.")
    _, f = preparar_orbita(metrica)
    if r_stop is not None:
        coeficientes_estaticos(metrica, r_stop)
    coeficientes_estaticos(metrica, r_max)
    A, B = coeficientes_estaticos(metrica, r0)
    estados, puntos, direcciones = _integrar(
        f, pendientes, float(r0), A, B, r_stop or 0., r_max, rtol, atol, phi_max, posiciones
    )
    fallos = np.count_nonzero(estados < 0)
    if fallos:
        raise RuntimeError(f"{fallos} órbitas sin resolver. Revisar dominio y phi_max.")
    return estados, puntos if posiciones else None, direcciones
