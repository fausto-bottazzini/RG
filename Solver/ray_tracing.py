"""Integración adaptativa de geodésicas nulas por lotes con eventos geométricos.

Cada rayo tiene su propio paso y parámetro afín. Los rayos terminados salen
del conjunto activo y sus resultados conservan el orden inicial del sensor.
"""

import numpy as np
from dataclasses import dataclass
from Solver.geodesica import GeodesicaEvaluator
from Solver.rk45 import compilar_rk45
import time

## Estados finales y rayos activos
STATUS_ACTIVE = 0
STATUS_ESCAPE = 1
STATUS_HORIZON = 2
STATUS_DISK = 3
STATUS_MAX_LAMBDA = 4
STATUS_STEP_FAILURE = 5 

EPS = np.finfo(float).eps

@dataclass
class RayTracingResult:
    """Estado final, motivo de detención y estadísticas de integración de cada rayo.

    estado contiene una fila (x, u) por rayo. status usa los códigos STATUS_* y
    parametro guarda el valor del parámetro afín alcanzado.
    """
    estado: np.ndarray
    status: np.ndarray
    parametro: np.ndarray
    pasos_aceptados: np.ndarray
    pasos_rechazados: np.ndarray

## Eventos geométricos

class RayEvent:
    """Evento geométrico que puede terminar un rayo."""
    code = STATUS_ESCAPE
    def detect(self, y0, y1):
        """Devuelve una máscara de cruces y la fracción del paso a la que ocurre cada uno."""
        raise NotImplementedError

class SurfaceEvent(RayEvent):
    """Superficie F(y) = 0 con filtro por sentido de cruce.

    direction vale +1 para valores crecientes, -1 para decrecientes y 0 para ambos.
    """

    def __init__(self, *, direction=0):
        """Valida el sentido de cruce de la superficie."""
        if direction not in (-1, 0, +1):
            raise ValueError("direction debe ser -1, 0 o +1.")
        self.direction = direction

    def value(self, y):
        """Evalúa la función con signo que define la superficie en cada estado del lote."""
        raise NotImplementedError

    def detect(self, y0, y1):
        """Detecta cambios de signo y estima la fracción del paso por interpolación lineal."""
        f0 = np.asarray(self.value(y0), dtype=float)
        f1 = np.asarray(self.value(y1), dtype=float)

        if self.direction > 0:
            detectado = ((f0 < 0.0) & (f1 >= 0.0))
        elif self.direction < 0:
            detectado = ((f0 > 0.0) & (f1 <= 0.0))
        else:
            detectado = (((f0 < 0.0) & (f1 >= 0.0)) | ((f0 > 0.0) & (f1 <= 0.0)))

        denominador = f1 - f0
        alpha = np.zeros_like(f0)
        np.divide(-f0, denominador, out=alpha, where=np.abs(denominador) > EPS)
        alpha = np.clip(alpha, 0.0, 1.0)
        return detectado, alpha

class CoordinateEvent(SurfaceEvent):
    """Cruce de una coordenada con un valor fijo."""

    def coordenada(self):
        """Devuelve el índice de la coordenada y el valor que define el evento."""
        raise NotImplementedError

    def value(self, y):
        """Resta el valor objetivo a la coordenada de cada rayo."""
        j, objetivo = self.coordenada()
        return y[:, j] - objetivo

    def candidatos(self, y0, y1):
        """Selecciona cruces antes de aplicar las restricciones geométricas del evento."""
        return super().detect(y0, y1)

    def valido(self, y):
        """Acepta todo cruce salvo que una subclase restrinja la superficie."""
        return True

    def refinar(self, y0, y1, k1, k7, h, alpha):
        """Refina el cruce con una interpolación cúbica de Hermite entre los extremos del paso.

        k1 y k7 son las derivadas inicial y final de RK45. Se aplican dos iteraciones
        de Newton y se usa el método de Brent si el residuo sigue siendo grande.
        Devuelve los estados interpolados y las fracciones de paso corregidas.
        """
        j, objetivo = self.coordenada()

        delta = y1 - y0
        c1 = h[:, None] * k1
        c2 = 3.0 * delta - 2.0 * c1 - h[:, None] * k7
        c3 = delta - c1 - c2

        f0 = y0[:, j] - objetivo

        for _ in range(2):
            f = f0 + alpha * (c1[:, j] + alpha * (c2[:, j] + alpha * c3[:, j]))
            df = c1[:, j] + alpha * (2.0 * c2[:, j] + 3.0 * alpha * c3[:, j])
            paso = np.divide(f, df, out=np.zeros_like(f), where=np.abs(df) > EPS)
            alpha = np.clip(alpha - paso, 0.0, 1.0)

        residuo = f0 + alpha * (c1[:, j] + alpha * (c2[:, j] + alpha * c3[:, j]))

        for i in np.flatnonzero(np.abs(residuo) > 1e-12 * max(1., abs(objetivo))):
            from scipy.optimize import brentq

            def evaluar(t):
                """Evalúa el residuo interpolado del rayo i en una fracción t del paso."""
                if t == 1.:
                    return y1[i, j] - objetivo
                return f0[i] + t * (c1[i, j] + t * (c2[i, j] + t * c3[i, j]))

            alpha[i] = brentq(evaluar, 0., 1., xtol=1e-14)  # Resuelve los cruces que Newton no refinó lo suficiente.

        a = alpha[:, None]
        y_hit = y0 + a * (c1 + a * (c2 + a * c3))
        return y_hit, alpha

class EscapeEvent(CoordinateEvent):
    """Detiene los rayos que cruzan hacia afuera la esfera de escape."""
    code = STATUS_ESCAPE

    def __init__(self, r_max, *, radial_index=1):
        """Fija el radio exterior y el índice radial en el estado."""
        super().__init__(direction=+1)
        self.r_max = float(r_max)
        self.radial_index = int(radial_index)

    def coordenada(self):
        """Devuelve la componente radial y el radio de escape."""
        return self.radial_index, self.r_max

class HorizonEvent(CoordinateEvent):
    """Detiene el rayo en un corte interior, normalmente justo fuera del horizonte."""
    code = STATUS_HORIZON

    def __init__(self, r_stop, *, radial_index=1):
        """Configura el cruce hacia radios decrecientes en r_stop."""
        super().__init__(direction=-1)
        self.r_stop = float(r_stop)
        self.radial_index = int(radial_index)

    def coordenada(self):
        """Devuelve la componente radial y el radio de corte."""
        return self.radial_index, self.r_stop

class DiskEvent(CoordinateEvent):
    """Detecta los cruces de una superficie de ángulo polar fijo dentro de un anillo."""
    code = STATUS_DISK

    def __init__(self, r_in, r_out, *, theta_disk=np.pi / 2.0, radial_index=1, theta_index=2):
        """Fija los bordes del disco y el ángulo polar en radianes, ecuatorial por defecto."""
        super().__init__(direction=0)
        self.r_in = float(r_in)
        self.r_out = float(r_out)
        self.theta_disk = float(theta_disk)
        self.radial_index = int(radial_index)
        self.theta_index = int(theta_index)

    def coordenada(self):
        """Devuelve el índice polar y el ángulo de la superficie."""
        return self.theta_index, self.theta_disk

    def valido(self, y):
        """Acepta cruces entre los radios interior y exterior, incluidos ambos bordes."""
        r = y[:, self.radial_index]
        return (r >= self.r_in) & (r <= self.r_out)

    def detect(self, y0, y1):
        """Estima el cruce linealmente cuando no se dispone de las etapas de RK45."""
        detectado, alpha = self.candidatos(y0, y1)

        i = np.flatnonzero(detectado)

        hit = y0[i] + alpha[i, None] * (y1[i] - y0[i])

        detectado[i] = self.valido(hit)

        return detectado, alpha

## Integración adaptativa

class SolverRayTracing:
    """Integrador de geodésicas nulas con paso adaptativo independiente por rayo."""

    def __init__(self, metrica, *, rtol=1e-7, atol=1e-9, safety=0.9, min_factor=0.2, max_factor=5.0, batch_max=3950): 
        """Prepara las ecuaciones y los límites de adaptación del paso.

        rtol y atol fijan la escala del error. batch_max limita el número de rayos
        que comparten una tanda de cálculo y sus arreglos temporales.
        """
        self.evaluator = GeodesicaEvaluator(metrica)
        self.dim = self.evaluator.dim
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.safety = float(safety)
        self.min_factor = float(min_factor)
        self.max_factor = float(max_factor)
        self._coordinate_indices = (self.evaluator._coordinate_indices)
        self._velocity_indices = (self.evaluator._velocity_indices)
        variables = tuple(metrica.coords) + self.evaluator.rhs_simbolica[:self.dim]
        self._paso = compilar_rk45(variables, self.evaluator.aceleraciones)
        self._buffers = None
        self.batch_max = int(batch_max)
        if self.batch_max <= 0:
            raise ValueError("batch_max debe ser positivo.")

    def _ensure_buffers(self, capacity):
        """Reserva espacio para las etapas de RK45 solo si la capacidad actual es insuficiente."""
        if (self._buffers is not None and self._buffers["capacity"] >= capacity):
            return
        
        shape = (capacity, 2*self.dim)
        self._buffers = {
            "capacity": capacity,
            "k1": np.empty(shape),
            "k7": np.empty(shape),
            "y5": np.empty(shape),
            "error_norm": np.empty(capacity, dtype=float),
            "factor": np.empty(capacity, dtype=float),
            "h_trial": np.empty(capacity, dtype=float),
            "accepted": np.empty(capacity, dtype=bool),
            "rejected": np.empty(capacity, dtype=bool),
        }

    def rhs(self, y, out=None):
        """Evalúa las derivadas de todas las filas de y y reutiliza out si se proporciona."""
        y = np.asarray(y, dtype=float)
        if y.ndim != 2:
            raise ValueError("y debe tener la forma (N, 2*dim).")
        if y.shape[1] != 2*self.dim:
            raise ValueError(f"y debe tener {2*self.dim} columnas.")

        if out is None:
            out = np.empty_like(y)

        x = y[:, :self.dim]
        u = y[:, self.dim:]

        args = (tuple(x[:, i] for i in self._coordinate_indices) + tuple(u[:, i] for i in self._velocity_indices))
        acc = self.evaluator._acceleration_function(*args)

        out[:, :self.dim] = u
        for i, value in enumerate(acc):
            out[:, self.dim + i] = value
        return out

    def step_rk4(self, y, h):
        """Avanza un paso clásico de Runge–Kutta de cuarto orden sin control de error."""
        k1 = self.rhs(y)
        k2 = self.rhs(y + 0.5 * h * k1)
        k3 = self.rhs(y + 0.5 * h * k2)
        k4 = self.rhs(y + h * k3)
        return y + (h / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)

    def _rk45(self, y, h):
        """Avanza un paso por rayo y conserva las derivadas de los extremos."""
        n = len(y)
        self._ensure_buffers(n)
        b = self._buffers
        y5 = b["y5"][:n]
        error = b["error_norm"][:n]
        self._paso(y, h, self.atol, self.rtol, b["k1"], b["k7"], y5, error)
        return y5, error

    def _factor_paso(self, error, aceptado, out=None):
        """Calcula el multiplicador del siguiente paso y fuerza una reducción tras un rechazo."""
        if out is None:
            out = np.empty_like(error)

        cero = error == 0.0
        out[cero] = self.max_factor
        no_cero = ~cero
        out[no_cero] = (self.safety * error[no_cero] ** (-1.0 / 5.0))

        if np.any(aceptado):
            out[aceptado] = np.clip(out[aceptado], self.min_factor, self.max_factor)

        rechazado = ~aceptado
        if np.any(rechazado):
            out[rechazado] = np.clip(out[rechazado], 0.1, 0.5)

        return out

    def _lambda_max_auto(self, y0, eventos, factor=10.0):
        """Estima un límite afín con los radios iniciales y la esfera de escape."""
        r0 = np.max(y0[:,1])
        r_max = None
        for evento in eventos:
            if isinstance(evento, EscapeEvent):
                r_max = evento.r_max
                break
        if r_max is None:
            raise ValueError("lambda_max = None requiere un EscapeEvent para calcular automáticamente el límite.")
        return factor * (r0 + r_max)

    def resolver(self, y0, *, lambda_max=None, h0=0.01, h_min=1e-8, h_max=np.inf, eventos=(), max_steps=1_000_000, progress=True, progress_interval=1.0):
        """Integra un conjunto de rayos hasta su primer evento válido o un límite numérico.

        Parámetros
        ----------
        y0 : ndarray de forma (N, 2*dim)
            Una fila por rayo con coordenadas y componentes del vector tangente.
        lambda_max : float, opcional
            Límite del parámetro afín. Si se omite, se estima a partir de EscapeEvent.
        h0, h_min, h_max : float
            Paso inicial y cotas de adaptación.
        eventos : iterable de RayEvent
            Superficies de detención. Si hay varias en un paso se elige la primera.
        max_steps : int
            Máximo de iteraciones del integrador.
        progress, progress_interval : bool, float
            Activación del informe de avance e intervalo en segundos.

        Devuelve
        --------
        RayTracingResult
            Datos finales en el orden original. Si se agota max_steps, los rayos
            pendientes conservan el código STATUS_ACTIVE.
        """
        y = np.asarray(y0, dtype=float)

        if y.ndim != 2:
            raise ValueError("y0 debe tener forma (N, 2*dim).")
        if y.shape[1] != 2 * self.dim:
            raise ValueError(f"y0 debe tener {2 * self.dim} columnas.")

        N = len(y)
        eventos = tuple(eventos)

        if lambda_max is None:
            lambda_max = self._lambda_max_auto(y, eventos)

        estado = np.empty_like(y0)
        status = np.full(N, STATUS_ACTIVE, dtype=np.int8)
        parametro = np.zeros(N, dtype=float)
        pasos_aceptados = np.zeros(N, dtype=int)
        pasos_rechazados = np.zeros(N, dtype=int)

        y_active = y0.copy()
        h_active = np.full(N, h0, dtype=float)
        parametro_active = np.zeros(N, dtype=float)
        ids_active = np.arange(N, dtype=int)
        n_active = N

        batch_max = min(self.batch_max, N)
        self._ensure_buffers(batch_max)
        b = self._buffers

        inicio = time.perf_counter()
        ultimo_reporte = inicio

        for _ in range(max_steps):
            if n_active == 0:
                break

            ## Informe de avance
            if progress:
                ahora = time.perf_counter()
                if ahora - ultimo_reporte >= progress_interval:
                    terminados = N - n_active
                    fraccion = terminados / N
                    elapsed = ahora - inicio

                    if terminados > 0:
                        eta = elapsed * (1.0 - fraccion) / fraccion
                        eta_txt = f"ETA~ {eta:7.1f} s"
                    else:
                        eta_txt = "ETA~    ---"

                    porcentaje = 100.0 * fraccion
                    ancho = 24
                    llenos = int(ancho * fraccion)
                    barra = "█" * llenos + "░" * (ancho - llenos)

                    print(
                        f"\rIntegrando [{barra}] "
                        f"{porcentaje:6.2f}% | "
                        f"finalizados={terminados:6d}/{N} | "
                        f"activos={n_active:6d} | "
                        f"t={elapsed:7.1f} s | "
                        f"{eta_txt}",
                        end="",
                        flush=True,
                    )

                    ultimo_reporte = ahora

            finished = np.zeros(n_active, dtype=bool)

            for inicio_batch in range(0, n_active, batch_max):
                fin_batch = min(inicio_batch + batch_max, n_active)
                n_batch = fin_batch - inicio_batch

                y_batch = y_active[inicio_batch:fin_batch]
                h_batch = h_active[inicio_batch:fin_batch]
                parametro_batch = parametro_active[inicio_batch:fin_batch]
                ids_batch = ids_active[inicio_batch:fin_batch]

                finished_batch = np.zeros(n_batch, dtype=bool)

                h_trial = b["h_trial"][:n_batch]

                restante = lambda_max - parametro_batch
                np.minimum(h_batch, restante, out=h_trial)

                y_new, error = self._rk45(y_batch, h_trial)

                accepted = b["accepted"][:n_batch]
                rejected = b["rejected"][:n_batch]

                np.less_equal(error, 1.0, out=accepted)
                np.logical_not(accepted, out=rejected)

                if np.any(rejected):
                    rej_idx = np.flatnonzero(rejected)

                    factor = self._factor_paso(error[rej_idx], np.zeros(len(rej_idx), dtype=bool), out=b["factor"][:len(rej_idx)])
                    h_nuevo = h_batch[rej_idx] * factor
                    fallo = h_nuevo < h_min

                    if np.any(fallo):
                        fallo_idx = rej_idx[fallo]
                        fallo_ids = ids_batch[fallo_idx]

                        status[fallo_ids] = STATUS_STEP_FAILURE
                        estado[fallo_ids] = y_batch[fallo_idx]
                        parametro[fallo_ids] = parametro_batch[fallo_idx]
                        pasos_rechazados[fallo_ids] += 1
                        finished_batch[fallo_idx] = True

                    if np.any(~fallo):
                        valid_idx = rej_idx[~fallo]

                        h_batch[valid_idx] = h_nuevo[~fallo]
                        pasos_rechazados[ids_batch[valid_idx]] += 1

                if np.any(accepted):
                    acc_idx = np.flatnonzero(accepted)
                    ids_acc = ids_batch[acc_idx]

                    y_prev = y_batch[acc_idx]
                    y_next = y_new[acc_idx]
                    h_acc = h_trial[acc_idx]
                    error_acc = error[acc_idx]

                    pasos_aceptados[ids_acc] += 1

                    evento_alpha = np.full(len(acc_idx), np.inf)

                    for evento in eventos:
                        refinar = isinstance(evento, CoordinateEvent)
                        detectar = evento.candidatos if refinar else evento.detect
                        mask, alpha = detectar(y_prev, y_next)

                        i = np.flatnonzero(mask)
                        if not i.size:
                            continue

                        a = alpha[i]

                        if refinar:
                            j = acc_idx[i]
                            hit, a = evento.refinar(y_prev[i], y_next[i], b["k1"][j], b["k7"][j], h_acc[i], a)
                            tomar = (a < evento_alpha[i]) & evento.valido(hit)
                        else:
                            hit = y_prev[i] + a[:, None] * (y_next[i] - y_prev[i])
                            tomar = a < evento_alpha[i]

                        i = i[tomar]  # Conserva el primer evento válido en parámetro afín.
                        j = acc_idx[i]
                        ids = ids_acc[i]

                        evento_alpha[i] = a[tomar]

                        estado[ids] = hit[tomar]
                        parametro[ids] = parametro_batch[j] + evento_alpha[i] * h_acc[i]
                        status[ids] = evento.code

                        finished_batch[j] = True

                    normales = ~np.isfinite(evento_alpha)

                    if np.any(normales):
                        normal_idx = acc_idx[normales]

                        y_batch[normal_idx] = y_next[normales]
                        parametro_batch[normal_idx] += (h_acc[normales])
                        factor = self._factor_paso(error_acc[normales], np.ones(np.sum(normales), dtype=bool), out=b["factor"][:np.sum(normales)])
                        h_batch[normal_idx] *= factor
                        h_batch[normal_idx] = np.clip( h_batch[normal_idx], h_min, h_max)

                        llego = (parametro_batch[normal_idx] >= lambda_max - EPS)

                        if np.any(llego):
                            lambda_idx = normal_idx[llego]
                            lambda_ids = ids_batch[lambda_idx]

                            estado[lambda_ids] = y_batch[lambda_idx]
                            parametro[lambda_ids] = parametro_batch[lambda_idx]
                            status[lambda_ids] = STATUS_MAX_LAMBDA

                            finished_batch[lambda_idx] = True

                finished[inicio_batch:fin_batch] = finished_batch

            if np.any(finished):
                keep_idx = np.flatnonzero(~finished)
                new_n = len(keep_idx)

                y_active[:new_n] = y_active[keep_idx]
                h_active[:new_n] = h_active[keep_idx]
                parametro_active[:new_n] = parametro_active[keep_idx]
                ids_active[:new_n] = ids_active[keep_idx]  # Los índices originales preservan el orden de los píxeles.

                n_active = new_n

        if n_active > 0:
            ids_remaining = ids_active[:n_active]
            estado[ids_remaining] = y_active[:n_active]
            parametro[ids_remaining] = parametro_active[:n_active]

        if progress:
            elapsed = time.perf_counter() - inicio

            if n_active == 0:
                print(
                    f"\rIntegrando ["
                    f"{'█' * 24}"
                    f"] 100.00% | "
                    f"finalizados={N:6d}/{N} | "
                    f"activos={0:6d} | "
                    f"t={elapsed:7.1f} s | "
                    f"ETA~    0.0 s"
                    + " " * 10
                )
            else:
                terminados = N - n_active
                porcentaje = 100.0 * terminados / N

                print(
                    f"\rIntegración detenida | "
                    f"{porcentaje:6.2f}% | "
                    f"finalizados={terminados:6d}/{N} | "
                    f"activos={n_active:6d} | "
                    f"t={elapsed:7.1f} s"
                    + " " * 10
                )

        return RayTracingResult(
            estado=estado,
            status=status,
            parametro=parametro,
            pasos_aceptados=pasos_aceptados,
            pasos_rechazados=pasos_rechazados,
        )
