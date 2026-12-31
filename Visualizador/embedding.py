"""Construcción de superficies de revolución a partir de una sección de la métrica."""

import numpy as np
from scipy.integrate import cumulative_trapezoid

class Embedding:
    """Representa una sección ortogonal (q, phi) mediante un perfil meridiano.

    La coordenada cilíndrica rho fija la circunferencia de cada paralelo.
    El perfil z se determina igualando las distancias radiales de la sección
    y de la superficie en el espacio ambiente.
    """

    def __init__(self, metrica, coordenadas=(1, 3), fijas=None, *, signo_z=1):
        """Selecciona los índices de q y phi y los valores fijos de las demás coordenadas.

        signo_z es el signo de dz² en el espacio ambiente. Vale +1 para un espacio
        euclídeo y -1 para una dirección temporal.
        """
        self.metrica = metrica
        self.q_index = coordenadas[0]
        self.phi_index = coordenadas[1]
        self.dim = metrica.g.dim

        if self.q_index == self.phi_index:
            raise ValueError("Las dos coordenadas de la sección deben ser diferentes.")
        if not (0 <= self.q_index < self.dim and 0 <= self.phi_index < self.dim):
            raise IndexError("Índice de coordenada fuera de rango.")
        
        if signo_z not in (-1, 1):
            raise ValueError("signo_z debe ser +1 o -1.")
        self.signo_z = signo_z

        self.fijas = {} if fijas is None else dict(fijas)
        self._validar_fijas()
        self._metric_num = metrica.numeric("metric")
        self._metric_indices = {indice: i for i, indice in enumerate(self._metric_num.indices)}
        self._validar_componentes()

    def _validar_fijas(self):
        """Exige un valor para cada coordenada ajena a la sección."""

        requeridas = set(range(self.dim))
        requeridas.remove(self.q_index)
        requeridas.remove(self.phi_index)
        faltantes = requeridas - set(self.fijas)

        if faltantes:
            raise ValueError(f"Las siguientes coordenadas deben estar fijadas: {sorted(faltantes)}")

        sobrantes = set(self.fijas) - requeridas

        if sobrantes:
            raise ValueError(f"No se pueden fijar las coordenadas de la sección: {sorted(sobrantes)}")

    def _validar_componentes(self):
        """Comprueba que existan las componentes diagonales de la sección elegida."""
        necesarios = ((self.q_index, self.q_index), (self.phi_index, self.phi_index))

        for indice in necesarios:
            if indice not in self._metric_indices:
                raise ValueError(f"La métrica no contiene el componente g{indice} necesario para el embedding.")

    def _metric_components(self, q):
        """Evalúa g_qq, g_phiphi y g_qphi en los puntos del perfil."""
        q = np.asarray(q, dtype=float)
        if q.ndim != 1:
            raise ValueError("q debe ser un array unidimensional.")

        coords = [0.0] * self.dim
        coords[self.q_index] = q

        for indice, valor in self.fijas.items():
            coords[indice] = valor

        valores = self._metric_num.evaluar_valores(*coords)

        def componente(i, j):
            """Adapta una componente al tamaño de q, incluidos ceros y valores constantes."""
            indice = self._metric_indices.get((i, j))

            if indice is None:
                return np.zeros_like(q)

            return np.broadcast_to(np.asarray(valores[indice], dtype=float), q.shape)

        g_qq = componente(self.q_index, self.q_index)
        g_phiphi = componente(self.phi_index, self.phi_index)
        g_qphi = componente(self.q_index, self.phi_index)

        return g_qq, g_phiphi, g_qphi

    def _embedding_profile(self, q):
        """Calcula rho = sqrt(g_phiphi) e integra dz/dq con z inicial igual a cero.

        Se exige una sección espacial sin término cruzado apreciable y un radicando
        no negativo dentro de la tolerancia de redondeo.
        """
        q = np.asarray(q, dtype=float)

        if q.ndim != 1:
            raise ValueError("q debe ser un array unidimensional.")
        if len(q) < 2:
            raise ValueError("Se necesitan al menos dos puntos.")
        if np.any(np.diff(q) <= 0):
            raise ValueError("Los valores de q deben ser estrictamente crecientes.")
        if not np.all(np.isfinite(q)):
            raise ValueError("q contiene valores no finitos.")
        if np.any(q <= 0):
            raise ValueError("Los valores de q deben pertenecer a un dominio físicamente válido para la métrica.")

        g_qq, g_phiphi, g_qphi = (self._metric_components(q))
        
        if not all(np.all(np.isfinite(g)) for g in (g_qq, g_phiphi, g_qphi)):
            raise ValueError("La métrica contiene componentes no finitas.")
        if np.any(g_qq <= 0):
            raise ValueError("La sección requiere g_qq positiva.")
        if np.any(g_phiphi <= 0):
            raise ValueError("La sección requiere g_phiphi positiva.")

        escala = max(1.0, np.max(np.abs(g_qq)), np.max(np.abs(g_phiphi)))
        tolerancia_cruzada = 1e-10 * escala

        if np.max(np.abs(g_qphi)) > tolerancia_cruzada:
            raise NotImplementedError("La sección tiene un término cruzado g_qphi != 0. " \
                                    "El embedding actual requiere g_qphi = 0.")

        rho = np.sqrt(g_phiphi)
        drho_dq = np.gradient(rho, q)
        radicando = self.signo_z * (g_qq - drho_dq**2)
        tolerancia_radicando = (1e-10 * np.maximum(1.0, np.abs(g_qq)))

        if np.any(radicando < -tolerancia_radicando):
            raise ValueError("El embedding isométrico no existe en todo el intervalo solicitado.")

        radicando[np.abs(radicando) <= tolerancia_radicando] = 0.0  # Suprime el ruido de redondeo.
        dz_dq = np.sqrt(radicando)
        z = cumulative_trapezoid(dz_dq, q, initial=0.0)

        return rho, z

    def surface(self, qmin, qmax, nq=300, nphi=200, *, power=1.0):
        """Devuelve las matrices X, Y, Z de forma (nq, nphi) y guarda el perfil para proyectar.

        Con power mayor que uno se concentran muestras cerca de qmin.
        """

        if not np.isfinite(power) or power < 1.0:
            raise ValueError("power debe ser finito y mayor o igual a 1.")
        if qmin >= qmax:
            raise ValueError("qmin debe ser menor que qmax.")
        if nq < 2 or nphi < 4:
            raise ValueError("Resolución insuficiente.")

        if power == 1.0:
            q = np.linspace(qmin, qmax, nq)
        else:
            u = np.linspace(0.0, 1.0, nq)
            q = qmin + (qmax - qmin) * u**power
            q[-1] = qmax

        rho, z = self._embedding_profile(q)

        self._q_profile = q
        self._rho_profile = rho
        self._z_profile = z

        phi = np.linspace(0.0, 2.0 * np.pi, nphi)

        Rho, Phi = np.meshgrid(rho, phi, indexing="ij")

        X = Rho * np.cos(Phi)
        Y = Rho * np.sin(Phi)
        Z = np.broadcast_to(z[:, None], Rho.shape)

        return X, Y, Z

    def project(self, resultado, *, return_mask=False):
        """Interpola sobre la superficie las muestras de la trayectoria que caen en su dominio.

        Con return_mask=True se devuelve además una máscara sobre la trayectoria
        original para conservar la correspondencia con el parámetro afín.
        """
        if not hasattr(self, "_q_profile"):
            raise RuntimeError("Debe construirse la superficie antes de proyectar.")

        q = np.asarray(resultado.y[self.q_index], dtype=float)
        phi = np.asarray(resultado.y[self.phi_index], dtype=float)

        if len(q) < 2:
            raise ValueError("La geodésica debe contener al menos dos puntos.")

        q_profile = self._q_profile
        rho_profile = self._rho_profile
        z_profile = self._z_profile

        qmin, qmax = q_profile[[0, -1]]
        tol = 64 * np.finfo(float).eps * max(1.0, abs(qmin), abs(qmax))
        mascara = (q >= qmin - tol) & (q <= qmax + tol)
        if not np.any(mascara):
            raise ValueError("La geodésica no interseca el intervalo del embedding.")
        
        q = np.clip(q[mascara], qmin, qmax)
        phi = phi[mascara]

        rho = np.interp(q, q_profile, rho_profile)
        z = np.interp(q, q_profile, z_profile)
        X = rho * np.cos(phi)
        Y = rho * np.sin(phi)

        if return_mask:
            return X, Y, z, mascara
        return X, Y, z

    def profile(self, q_values):
        """Interpola rho y z en el intervalo cubierto por la última llamada a surface."""

        if not hasattr(self, "_q_profile"):
            raise RuntimeError("Debe construirse la superficie antes de evaluar el perfil.")

        q_values = np.asarray(q_values, dtype=float)
        qmin = self._q_profile[0]
        qmax = self._q_profile[-1]

        if not np.all(np.isfinite(q_values)):
            raise ValueError("Las coordenadas deben ser finitas.")
        if np.any((q_values < qmin) | (q_values > qmax)):
            raise ValueError(f"Coordenadas fuera del dominio [{qmin}, {qmax}].")

        rho = np.interp(q_values, self._q_profile, self._rho_profile)
        z = np.interp(q_values, self._q_profile, self._z_profile)

        return rho, z
