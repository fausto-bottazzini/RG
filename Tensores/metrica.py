"""Interfaz común de las métricas y acceso bajo demanda a sus cantidades geométricas."""

from abc import ABC, abstractmethod
import sympy as sp

from Tensores.cache import TensorCache, CacheNumerico 
from Tensores.tensor import Tensor

from Tensores.derivadas import DerivadasMetrica, DerivadasChristoffel
from Tensores.christoffel import Christoffel
from Tensores.Riemann import Riemann
from Tensores.ricci import Ricci
from Tensores.escalar import EscalarCurvatura

class Metrica(ABC):
    """Base de las geometrías simbólicas del proyecto.

    Cada subclase define coords, params y tensor_metrico. Las cantidades se
    reutilizan una vez calculadas. Para cambiar los parámetros de una geometría
    conviene crear otra instancia.
    """

    def __init__(self):
        """Inicializa las coordenadas, los parámetros y las referencias de caché."""
        self.coords = None
        self.params = {}
        self._g = None
        self._g_inv = None
        self._cache = None
        self._numeric_cache = None

    @abstractmethod
    def tensor_metrico(self):
        """Construye el tensor covariante g en el orden declarado por coords."""
        pass

    def tensor_metrico_inverso(self):
        """Permite proporcionar una inversa analítica. None delega la inversión a SymPy."""
        return None

    @property
    def g(self): 
        """Tensor métrico covariante, construido en el primer acceso."""
        if self._g is None:
            self._g = self.tensor_metrico()
        return self._g

    @property
    def g_inv(self):
        """Métrica contravariante obtenida de la inversa analítica o matricial."""
        if self._g_inv is None:
            g_inv = self.tensor_metrico_inverso()

            if g_inv is None:
                g_inv = Tensor.from_matrix(self.g.to_matrix().inv())

            self._g_inv = g_inv
        return self._g_inv
    
    @property
    def cache(self):
        """Caché de resultados simbólicos de esta geometría en memoria y en disco."""
        if self._cache is None:
            self._cache = TensorCache(self)
        return self._cache

    @property
    def numeric_cache(self):
        """Caché en memoria de las funciones numéricas de la instancia."""
        if self._numeric_cache is None:
            self._numeric_cache = CacheNumerico(self)
        return self._numeric_cache

    def derivadas(self):
        """Devuelve las derivadas parciales de g con el índice de derivación al final."""
        dg = self.cache.load("derivadas")
        if dg is None:
            dg = DerivadasMetrica(self)
            self.cache.save("derivadas", dg)
        return dg   

    def christoffel(self):
        """Devuelve los símbolos de la conexión de Levi-Civita."""
        Gamma = self.cache.load("christoffel")
        if Gamma is None:
            Gamma = Christoffel(self)
            self.cache.save("christoffel", Gamma)
        return Gamma

    def derivadas_christoffel(self):
        """Devuelve las derivadas parciales de los símbolos de Christoffel."""
        dGamma = self.cache.load("derivadas_christoffel")
        if dGamma is None:
            dGamma = DerivadasChristoffel(self)
            self.cache.save("derivadas_christoffel", dGamma)
        return dGamma

    def riemann(self):
        """Devuelve la curvatura de Riemann con el primer índice elevado."""
        R = self.cache.load("riemann")
        if R is None:
            R = Riemann(self)
            self.cache.save("riemann", R)
        return R

    def ricci(self):
        """Devuelve la contracción del primer y tercer índice de Riemann."""
        Ric = self.cache.load("ricci")
        if Ric is None:
            Ric = Ricci(self)
            self.cache.save("ricci", Ric)
        return Ric

    def escalar_curvatura(self):
        """Devuelve la expresión simbólica de la traza métrica de Ricci."""
        R = self.cache.load("escalar_curvatura")
        if R is None:
            R = EscalarCurvatura(self)
            self.cache.save("escalar_curvatura", R)
        return R.value

    def borrar_cache(self):
        """Vacía las cachés de cálculos simbólicos y numéricos en memoria."""
        self.cache.clear()
        self.numeric_cache.clear()

    def borrar_cache_numerico(self):
        """Descarta únicamente los evaluadores numéricos en memoria."""
        self.numeric_cache.clear()

    def borrar_cache_disco(self):
        """Elimina la caché de esta métrica en disco y vacía sus dos cachés en memoria."""
        self.cache.clear_disk()
        self.numeric_cache.clear()

    def numeric(self, name, modules="numpy"):
        """Obtiene un TensorNumerico para evaluar la cantidad indicada por name.

        Se admiten metric, inverse_metric, derivadas, christoffel, derivadas_christoffel,
        riemann y ricci. modules elige el backend de lambdify en la primera compilación.
        """

        if name == "metric":
            tensor = self.g

        elif name == "inverse_metric":
            tensor = self.g_inv

        elif name == "derivadas":
            tensor = self.derivadas()

        elif name == "christoffel":
            tensor = self.christoffel()

        elif name == "derivadas_christoffel":
            tensor = self.derivadas_christoffel()

        elif name == "riemann":
            tensor = self.riemann()

        elif name == "ricci":
            tensor = self.ricci()

        else:
            raise ValueError(f"Cantidad numérica desconocida: {name}")

        return self.numeric_cache.get(name, tensor, modules=modules)
