"""Almacenamiento de tensores simbólicos en disco y de evaluadores numéricos en memoria."""

import hashlib
import pickle 
import shutil
from pathlib import Path
import sympy as sp
import config 
from Tensores.tensor import TensorNumerico

class TensorCache:
    """Conserva los cálculos simbólicos de una métrica en memoria y en archivos pickle."""

    def __init__(self, metric, cache_dir=None):
        """Prepara un directorio distinto por métrica dentro de la caché configurada."""
        self.metric = metric
        self.memory = {}
        self.cache_dir = Path(cache_dir) if cache_dir is not None else config.CACHE_DIR
        self.cache_dir.mkdir(exist_ok=True)
        self.metric_id = self._build_metric_hash()
        self.path = self.cache_dir / self.metric_id 
        self.path.mkdir(exist_ok=True)

    def _build_metric_hash(self):
        """Identifica la geometría por su matriz simbólica, coordenadas y parámetros."""
        txt = (sp.srepr(self.metric.g.to_matrix()) + repr(self.metric.coords) + repr(self.metric.params))
        return hashlib.sha256(txt.encode()).hexdigest()[:16]

    def save(self, name, obj):
        """Registra el objeto en memoria y lo serializa en el directorio de la métrica."""
        self.memory[name] = obj
        filename = self.path / f"{name}.pkl"
        with open(filename, "wb") as f:
            pickle.dump(obj, f)

    def load(self, name):
        """Busca primero en memoria y luego en disco. Devuelve None si falta el objeto."""
        if name in self.memory:
            return self.memory[name]
        filename = self.path / f"{name}.pkl"
        if filename.exists():
            with open(filename, "rb") as f:
                obj = pickle.load(f)

            if hasattr(obj, "metrica"):
                obj.metrica = self.metric

            self.memory[name] = obj
            return obj
        return None

    def exists(self, name):
        """Comprueba si el nombre figura en memoria o tiene un archivo asociado."""
        if name in self.memory:
            return True
        filename = self.path / f"{name}.pkl"
        return filename.exists()

    def clear(self):
        """Vacía la caché simbólica en memoria y conserva los archivos."""
        self.memory.clear()

    def clear_disk(self):
        """Vacía la memoria y recrea el directorio de caché de esta métrica."""
        self.memory.clear()
        if self.path.exists():
            shutil.rmtree(self.path)
        self.path.mkdir(exist_ok=True)


class CacheNumerico:
    """Reutiliza evaluadores de componentes tensoriales durante la vida de la métrica."""

    def __init__(self, metric):
        """Asocia un diccionario de evaluadores a la métrica indicada."""
        self.metric = metric
        self.memory = {}

    def get(self, name, tensor, modules="numpy"):
        """Compila las componentes con lambdify o recupera el evaluador por nombre.

        La clave es name. Si cambia modules hay que vaciar la caché numérica
        para volver a compilar una cantidad ya evaluada.
        """
        if name in self.memory:
            return self.memory[name]

        indices = tuple(tensor.keys())
        expressions = tuple(tensor[idx] for idx in indices)

        funcion = sp.lambdify(self.metric.coords, expressions, modules=modules, cse=True)
        numeric_tensor = TensorNumerico(metric=self.metric, rank=tensor.rank, dim=tensor.dim, indices=indices, funcion=funcion)

        self.memory[name] = numeric_tensor
        return numeric_tensor

    def clear(self):
        """Descarta las funciones numéricas compiladas de esta instancia."""
        self.memory.clear()
