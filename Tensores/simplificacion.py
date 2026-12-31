"""Transformaciones simbólicas opcionales que conservan el tensor original.

La simplificación componente por componente puede dominar el costo del cálculo,
por eso se aplica explícitamente cuando interesa la forma de una expresión.
"""

import sympy as sp
from Tensores.tensor import Tensor

def simplify_tensor(tensor):
    """Aplica simplify a cada componente y conserva los resultados distintos de cero."""
    result = Tensor(rank=tensor.rank, dim=tensor.dim)
    for idx, value in tensor.items():
        simplified = sp.simplify(value)
        if simplified != 0:
            result[idx] = simplified
    return result

def factor_tensor(tensor):
    """Factoriza cada componente simbólica y devuelve un tensor nuevo."""
    result = Tensor(rank=tensor.rank, dim=tensor.dim)
    for idx, value in tensor.items():
        factored = sp.factor(value)
        if factored != 0:
            result[idx] = factored
    return result

def together_tensor(tensor):
    """Reúne las fracciones de cada componente sobre un denominador común."""
    result = Tensor(rank=tensor.rank, dim=tensor.dim)
    for idx, value in tensor.items():
        togethered = sp.together(value)
        if togethered != 0:
            result[idx] = togethered
    return result
