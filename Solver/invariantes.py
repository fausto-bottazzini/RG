"""Normalización de vectores tangentes y control de invariantes a lo largo de geodésicas."""

import numpy as np
import sympy as sp

from Metricas.FLRW import FLRW
from Metricas.kerr import Kerr

class Invariantes:
    """Evalúa la norma, la energía, el momento angular y la constante de Carter.

    El estado y concatena posición y vector tangente. La conservación de cada
    cantidad depende de las simetrías de la métrica.
    """

    def __init__(self, metrica):
        """Prepara la métrica numérica e identifica los modelos FLRW con expansión variable."""
        self.metrica = metrica
        self.dim = metrica.g.dim
        self._metric_num = metrica.numeric("metric")

        self._a = None
        self._a_variable = False

        if isinstance(metrica, FLRW):
            t = metrica.coords[0]
            a = sp.sympify(metrica.params["a"])

            self._a = sp.lambdify(t, a, "numpy")
            self._a_variable = a.has(t)

    def _metric_matrix(self, coords):
        """Reconstruye la matriz métrica densa a partir de sus componentes no nulas."""
        valores = self._metric_num.evaluar_valores(*coords)
        g = np.zeros((self.dim, self.dim), dtype=float)
        for idx, valor in zip(self._metric_num.indices, valores):
            g[idx] = valor
        return g

    def _momento_covariante(self, g, u):
        """Baja el índice del vector tangente para obtener p_μ = g_μν u^ν."""
        return g @ u

    def evaluar(self, y):
        """Devuelve los diagnósticos de un estado y usa NaN si Carter no corresponde."""
        y = np.asarray(y, dtype=float)
        coords = y[:self.dim]
        u = y[self.dim:]
        g = self._metric_matrix(coords)
        p = self._momento_covariante(g, u)
        norma = np.dot(p, u)
        energia = -p[0]
        momento_angular = p[3]
        carter = self._carter(coords, p, norma, energia, momento_angular)
        return {"norma": norma, "energia": energia, "momento_angular": momento_angular, "carter": carter}

    def norma(self, y):
        """Calcula la contracción del vector tangente consigo mismo."""
        return self.evaluar(y)["norma"]

    def killing(self, y, vector):
        """Calcula p_μ ξ^μ, constante si ξ es un vector de Killing."""
        y = np.asarray(y, dtype=float)
        coords = y[:self.dim]
        u = y[self.dim:]
        g = self._metric_matrix(coords)
        xi = np.asarray(vector, dtype=float)
        return np.einsum("ij,i,j->", g, xi, u)

    def energia(self, y):
        """Devuelve -p_t, que se conserva si la métrica es estacionaria."""
        return self.evaluar(y)["energia"]

    def momento_angular(self, y, indice=3):
        """Devuelve el momento covariante de la coordenada indicada, por defecto p_phi."""
        y = np.asarray(y, dtype=float)
        coords = y[:self.dim]
        u = y[self.dim:]
        g = self._metric_matrix(coords)
        return np.dot(g[indice], u)

    def _carter(self, coords, p, norma, energia, momento_angular):
        """Evalúa Q en coordenadas de Boyer–Lindquist para Kerr."""
        if not isinstance(self.metrica, Kerr):
            return np.nan
        a = float(self.metrica.params["a"])
        theta = coords[2]
        mu2 = -norma
        p_theta = p[2]
        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)
        return (p_theta**2 + cos_theta**2 * (a**2 * (mu2 - energia**2) + momento_angular**2 / sin_theta**2))

    def trayectoria(self, resultado):
        """Agrupa los diagnósticos por cantidad y por muestra del parámetro afín.

        Para rayos nulos en FLRW con energía inicial distinta de cero se incluye
        aE, el producto conservado del factor de escala por la energía.
        """
        estados = resultado.y.T
        n = len(estados)
        norma = np.empty(n, dtype=float)
        energia = np.empty(n, dtype=float)
        momento = np.empty(n, dtype=float)
        carter = np.empty(n, dtype=float)

        for i, estado in enumerate(estados):
            valores = self.evaluar(estado)
            norma[i] = valores["norma"]
            energia[i] = valores["energia"]
            momento[i] = valores["momento_angular"]
            carter[i] = valores["carter"]

        datos = {"lambda": resultado.t, "norma": norma, "energia": energia, "momento_angular": momento, "carter": carter}

        if self._a is not None and n and energia[0] != 0:
            tol = 1e-10 * min(1.0, energia[0]**2)
            if abs(norma[0]) <= tol:
                datos["aE"] = self._a(resultado.y[0]) * energia

        return datos
    
    def errores(self, resultado):
        """Calcula las desviaciones absolutas y relativas respecto del estado inicial.

        En FLRW con a(t) variable se excluye la energía del control de conservación.
        """
        datos = self.trayectoria(resultado)
        errores = {}
        
        if self._a_variable:        # La energía puede variar en FLRW dinámico.
            datos["energia"] = np.full_like(datos["energia"], np.nan)

        nombres = [key for key in datos if key != "lambda"]

        for nombre in nombres:
            valores = datos[nombre]
            inicial = valores[0]
            diferencia = np.abs(valores - inicial)
            escala = max(abs(inicial), np.finfo(float).eps)
            
            errores[nombre] = {
                "absoluto": diferencia,
                "max_absoluto": np.max(diferencia),
                "relativo": diferencia / escala,
                "max_relativo": np.max(diferencia / escala),
            }

        return errores

class Condiciones:
    """Construye y valida vectores tangentes temporales, nulos o espaciales."""
    TIPOS = {"timelike": -1.0, "null": 0.0, "spacelike": 1.0}

    def __init__(self, metrica):
        """Asocia los índices de la métrica con sus posiciones en el vector de valores."""
        self.metrica = metrica
        self.dim = len(metrica.coords)
        self._metric_num = metrica.numeric("metric")
        self._metric_indices = {indice: i for i, indice in enumerate(self._metric_num.indices)}

    def _vector_metric(self, x):
        """Evalúa las componentes almacenadas de la métrica en x."""
        x = np.asarray(x, dtype=float)
        if x.shape != (self.dim,):
            raise ValueError(f"x debe tener dimension {self.dim}.")

        valores = self._metric_num.evaluar_valores(*x)
        return valores

    def normalizacion(self, x, u):
        """Calcula g_μν u^μ u^ν sin construir una matriz densa."""
        x = np.asarray(x, dtype=float)
        u = np.asarray(u, dtype=float)

        if x.shape != (self.dim,):
            raise ValueError(f"x debe tener dimension {self.dim}.")
        if u.shape != (self.dim,):
            raise ValueError(f"u debe tener dimension {self.dim}.")

        valores = self._vector_metric(x)
        norma = 0.0

        for indice, posicion in self._metric_indices.items():
            mu, nu = indice
            norma += valores[posicion] * u[mu] * u[nu]
        return float(norma)

    def validar(self, x, u, tipo = "timelike", atol=1e-10, rtol=1e-10):
        """Compara la norma con la requerida y devuelve el valor, el error y el resultado."""
        if tipo not in self.TIPOS:
            raise ValueError(f"Tipo desconocido: {tipo}. Usar uno de {tuple(self.TIPOS)}.")

        objetivo = self.TIPOS[tipo]
        valor = self.normalizacion(x,u)
        error = valor - objetivo
        escala = max(1.0, abs(objetivo))
        cumple = abs(error) <= (atol + rtol * escala)

        return {"cumple": cumple, "tipo": tipo, "objetivo": objetivo, "valor": valor, "error": error}

    def _metric_component(self, valores, mu, nu):
        """Busca g_μν entre las componentes almacenadas y devuelve cero si está ausente."""
        posicion = self._metric_indices.get((mu,nu))
        if posicion is None:
            return 0.0
        return valores[posicion]

    def normalizar(self, x, u, tipo = "timelike", componente=0, signo=None):
        """Resuelve la normalización para una componente y devuelve una copia de u.

        tipo selecciona la norma objetivo. componente indica la incógnita, por defecto
        la temporal. signo permite elegir una rama de la ecuación cuadrática.
        Sin signo explícito se prefiere una solución no negativa.
        """

        if tipo not in self.TIPOS:
            raise ValueError(f"Tipo desconocido: {tipo}. Usar uno de {tuple(self.TIPOS)}.")
        if not 0 <= componente < self.dim:
            raise IndexError("Indice de componente fuera de rango.")

        x = np.asarray(x, dtype=float)
        u = np.asarray(u, dtype=float).copy()

        if x.shape != (self.dim,):
            raise ValueError(f"x debe tener dimension {self.dim}.")
        if u.shape != (self.dim,):
            raise ValueError(f"u debe tener dimension {self.dim}.")        

        valores = self._vector_metric(x)
        objetivo = self.TIPOS[tipo]

        a = componente
        A = self._metric_component(valores, a, a)
        
        B = 0.0
        for otro in range(self.dim):
            if otro == a:
                continue
            indice = (a, otro)
            if indice in self._metric_indices:
                posicion = self._metric_indices[indice]
                B += 2.0 * valores[posicion] * u[otro]

        C = 0.0
        for (mu, nu), posicion in self._metric_indices.items():
            if mu == a or nu == a:
                continue
            C += (valores[posicion]* u[mu] * u[nu])

        discriminante = (B**2 - 4.0 * A * (C - objetivo))
        tolerancia = 1e-12 * max(1.0, abs(B**2), abs(4.0 * A * (C - objetivo)))

        if discriminante < -tolerancia:
            raise ValueError("No existe una solucion real para la componente solicitada con las condiciones dadas.")
        discriminante = max(discriminante, 0.0)  # Absorbe el redondeo cerca de una raíz doble.
        raiz = np.sqrt(discriminante)
        soluciones = ((-B + raiz) / (2.0 * A), (-B - raiz) / (2.0 * A))

        if signo is None:
            candidatos = [valor for valor in soluciones if valor >= 0]
            if not candidatos:
                candidatos = list(soluciones)
            u[a] = candidatos[0]
        else:
            candidatos = [valor for valor in soluciones if np.sign(valor) == np.sign(signo) or np.isclose(valor, 0.0)]
            if not candidatos:
                raise ValueError("No existe una solución con el signo solicitado.")
            u[a] = candidatos[0]

        return u
