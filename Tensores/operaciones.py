"""Operaciones tensoriales y cambio entre la base coordenada y la tétrada de un observador."""

from Tensores.tensor import Tensor
import numpy as np

def suma(A, B):
    """Suma componentes de dos tensores de igual rango y dimensión en un tensor nuevo."""
    if A.rank != B.rank:
        raise ValueError("Los tensores deben tener el mismo rango para sumarse.")
    if A.dim != B.dim:
        raise ValueError("Los tensores deben tener la misma dimensión para sumarse.")
    
    C = Tensor(rank=A.rank, dim=A.dim)

    for idx, value in A.items():
        C[idx] = value
    for idx, value in B.items():
        C[idx] = C[idx] + value
    return C

def escalar(a, A):
    """Multiplica las componentes almacenadas de A por el escalar a."""
    B = Tensor(rank=A.rank, dim=A.dim)
    for idx, value in A.items():
        B[idx] = a * value
    return B

def producto_tensorial(A, B):
    """Forma el producto tensorial concatenando los índices de A y B, en ese orden."""
    C = Tensor(rank=A.rank + B.rank, dim=A.dim)

    for idx_A, value_A in A.items():
        for idx_B, value_B in B.items():
            idx_C = idx_A + idx_B
            C[idx_C] = value_A * value_B
    return C

def contraccion(T, axis1, axis2):
    """Suma sobre los índices coincidentes de axis1 y axis2 y elimina ambos ejes."""
    C = Tensor(rank=T.rank - 2, dim=T.dim)
    for idx, value in T.items():
        if idx[axis1] != idx[axis2]:
            continue

        new_idx = tuple(idx[i] for i in range(T.rank) if i not in (axis1, axis2))

        C[new_idx] += value
    return C

def producto_metrico(g,u,v):
    """Calcula g_μν u^μ v^ν en una base coordenada."""
    return np.einsum("i,ij,j->", u, g, v)

def _proyectar_espacial(g, u, v):
    """Proyecta v sobre el espacio ortogonal a u suponiendo que g(u, u) = -1."""
    return v + producto_metrico(g, u, v) * u

def tetrada_obs(metrica, x, u, *, tolerancia=1e-12):
    """Construye una base ortonormal adaptada al observador de cuadrivelocidad u en x.

    La primera fila contiene u. Las demás se obtienen proyectando los vectores
    coordenados y aplicando Gram–Schmidt con el producto métrico.
    """
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)

    dim = metrica.g.dim

    if x.shape != (dim,): 
        raise ValueError(f"X debe tener dimensión {dim}.")
    if u.shape != (dim,):
        raise ValueError(f"U debe tener dimension {dim}.")

    metric_num = metrica.numeric("metric")
    valores = metric_num.evaluar_valores(*x)

    g = np.zeros((dim,dim), dtype=float)

    for idx, valor in zip(metric_num.indices, valores):
        g[idx] = valor
    
    norma_u = producto_metrico(g, u, u)
    if not np.isclose(norma_u, -1.0, atol=tolerancia, rtol=tolerancia):
        raise ValueError(f"El vector del observador debe estar normalizado a -1.",
                         f"Norma obtenida: {norma_u}")

    tetrada = np.empty((dim,dim), dtype=float)
    tetrada[0] = u

    candidatos = np.eye(dim)
    n_espaciales = dim - 1 
    n = 0
    for candidato in candidatos:
        v = _proyectar_espacial(g, u, candidato)  # Elimina la componente temporal en el marco del observador.

        for j in range(1, n + 1):
            e = tetrada[j]
            v -= producto_metrico(g, e, v) * e

        norma_v = producto_metrico(g, v, v)
        if norma_v <= tolerancia:
            continue

        tetrada[n + 1] = v / np.sqrt(norma_v)
        n += 1

        if n == n_espaciales:
            break
    if n != n_espaciales:
        raise ValueError("No fue posible construir una tetrada espacial completa.")

    return tetrada

def transformar_vector(e, v_loc):
    """Convierte vectores locales a la base coordenada usando los vectores fila de e.

    v_loc admite un vector de forma (dim,) o un lote de forma (N, dim).
    """
    e = np.asarray(e, dtype=float)
    v_loc = np.asarray(v_loc, dtype=float)

    if v_loc.ndim == 1:
        return np.einsum("a,am->m", v_loc, e)
    if v_loc.ndim == 2:
        return np.einsum("na,am->nm", v_loc, e)
    raise ValueError("v_loc debe tener forma (dim,) o (N, dim).")
