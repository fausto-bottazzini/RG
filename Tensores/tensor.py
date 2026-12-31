"""Representación dispersa de tensores simbólicos y evaluación numérica por componentes."""

import sympy as sp

class Tensor:
    """Tensor simbólico con índices auxiliares para filtrar componentes por eje.

    Las componentes ausentes valen cero. El orden y la posición de los índices
    contravariantes y covariantes dependen de la cantidad representada.
    """

    def __init__(self, rank, dim):
        """Fija el rango y la dimensión común a todos los ejes."""
        self.rank = rank
        self.dim = dim
        self.index = [{} for _ in range(rank)]
        self.data = {}

    def __getstate__(self):
        """Excluye la referencia a la métrica al serializar las componentes."""
        state = self.__dict__.copy()
        state.pop("metrica", None)
        return state

    def __getitem__(self, index):
        """Lee una componente o devuelve el cero simbólico si está ausente."""
        return self.data.get(index, sp.Integer(0))

    def __setitem__(self, index, value):
        """Actualiza la componente y los índices auxiliares o elimina la entrada si vale cero."""
        if value == 0:
            self._remove(index)
            return
        if index in self.data:
            self.data[index] = value
            return

        self.data[index] = value
        for axis, idx in enumerate(index):
            self.index[axis].setdefault(idx, set()).add(index)

    def _remove(self, index):
        """Quita una entrada del diccionario y de los conjuntos de búsqueda por eje."""
        if index not in self.data:
            return
        
        del self.data[index]
        for axis, idx in enumerate(index):
            candidates = self.index[axis].get(idx)
            
            if candidates is None:
                continue

            candidates.discard(index)
            if not candidates:
                del self.index[axis][idx]

    def by_index(self, axis, value):
        """Devuelve los índices completos cuya posición axis coincide con value."""
        return self.index[axis].get(value, set())

    def select(self, filters=None):
        """Itera sobre pares de índice y valor que cumplen los filtros por eje.

        La búsqueda empieza por el filtro con menos candidatos.
        """
        if filters is None:
            yield from self.items()
            return

        axis, value = min(filters.items(), key=lambda item: len(self.by_index(*item)))
        candidates = self.by_index(axis, value)  # Se recorre el conjunto de candidatos más pequeño.

        for idx in candidates:
            if all(idx[a] == v for a, v in filters.items()):
                yield idx, self.data[idx]

    def __contains__(self, index):
        """Indica si el índice está almacenado explícitamente."""
        return index in self.data

    def keys(self):
        """Devuelve los índices almacenados."""
        return self.data.keys()

    def values(self):
        """Devuelve las expresiones simbólicas almacenadas."""
        return self.data.values()

    def items(self):
        """Devuelve los pares de índice y expresión simbólica."""
        return self.data.items()

    def __len__(self):
        """Cuenta las componentes almacenadas."""
        return len(self.data)

    @property
    def shape(self):
        """Dimensiones que tendría el tensor en representación densa."""
        return (self.dim,) * self.rank

    @property
    def nnz(self):
        """Número de componentes explícitas de la representación dispersa."""
        return len(self.data)

    @classmethod
    def from_matrix(cls, matrix):
        """Convierte una matriz cuadrada de SymPy en un tensor de rango dos."""
        dim = matrix.rows
        T = cls(rank = 2, dim = dim)
        for i in range(dim):
            for j in range(dim):
                if matrix[i, j] != 0:
                    T[i, j] = matrix[i, j]
        return T

    def to_matrix(self):
        """Reconstruye una matriz densa de SymPy a partir de un tensor de rango dos."""
        M = sp.zeros(self.dim)
        for idx, value in self.items():
            M[idx] = value 
        return M

    def clear(self):
        """Elimina las componentes y reinicia los índices auxiliares."""
        self.data.clear()
        self.index = [{} for _ in range(self.rank)]

    def __repr__(self):
        """Resume el rango, la dimensión y la cantidad de componentes almacenadas."""
        return (f"{self.__class__.__name__}"
                f"(rank={self.rank}, dim={self.dim}, nnz={self.nnz})")


class TensorNumerico:
    """Evaluador numérico de las componentes de un tensor disperso.

    Una sola función evalúa todas las componentes siguiendo el orden de indices.
    """

    def __init__(self, metric, rank, dim, indices, funcion):
        """Asocia cada índice con su posición en la salida de la función numérica."""
        self.metrica = metric
        self.rank = rank
        self.dim = dim
        self._indices = tuple(indices)
        self._funcion = funcion
        self._index_map = {idx: i for i, idx in enumerate(self._indices)}

    @property
    def indices(self):
        """Tupla de índices en el orden que usa evaluar_valores."""
        return self._indices

    @property
    def nnz(self):
        """Cantidad de componentes incluidas en la función compilada."""
        return len(self._indices)

    def evaluar(self, *coords):
        """Evalúa el tensor en las coordenadas dadas y devuelve un diccionario por índice."""
        valores = self._funcion(*coords)
        return dict(zip(self._indices, valores))

    def evaluar_componente(self, idx, *coords):
        """Devuelve el valor de idx en el punto indicado o cero si la componente está ausente."""
        valores = self._funcion(*coords)
        pos = self._index_map.get(idx)
        if pos is None:
            return 0.0
        return valores[pos]

    def evaluar_valores(self, *coords):
        """Evalúa las componentes almacenadas en el mismo orden que indices."""
        return self._funcion(*coords)

    def __iter__(self):
        """Recorre los índices en el orden de evaluación."""
        return iter(self._indices)

    def __len__(self):
        """Cuenta las componentes que evalúa la función numérica."""
        return len(self._indices)

    def keys(self):
        """Devuelve la secuencia de índices almacenados."""
        return self._indices

    def values(self):
        """Invoca el evaluador sin argumentos. Requiere una función que admita esa llamada."""
        return self.evaluar_valores()

    def items(self):
        """Empareja los índices con la evaluación sin argumentos de la función."""
        valores = self.evaluar_valores()
        return zip(self._indices, valores)

    def __repr__(self):
        """Resume la estructura numérica sin evaluar las componentes."""
        return (f"{self.__class__.__name__}" f"(rank={self.rank}, dim={self.dim}, nnz={self.nnz})")
