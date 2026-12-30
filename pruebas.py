import sys

import numpy as np

from Metricas.schwarzschild import Schwarzschild


RTOL = 1e-9
ATOL = 1e-11


def prueba_raytracing(n=96, repeticiones=1):
    """Contrasta los dos integradores con la sombra analítica y prueba la grilla."""
    from Plots.RayTracing import lensing
    from Solver.ray_tracing import STATUS_ESCAPE, STATUS_HORIZON
    from Visualizador.RayTracing.render import RayTracingRenderer

    if n < 2 or repeticiones < 1:
        raise ValueError("Se necesita n >= 2 y al menos una repetición.")

    r0, fov = 35., 57.
    metrica = Schwarzschild(M=1.)
    x0, _ = lensing.construir_observador(metrica, r0)
    d = lensing.construir_camara(x0, (n, n), fov).rays()
    impacto = r0 * np.hypot(d[:, 1], d[:, 2]) / np.sqrt(1 - 2/r0)
    captura = impacto < 3*np.sqrt(3)

    opciones = dict(metrica=metrica, fondo="grilla", resolucion=(n, n), ss=1,
                    r0=r0, fov=fov, r_max=100., show=False, animar=False)
    for _ in range(repeticiones):
        _, orbital = lensing.main(simetria=True, **opciones)
        _, general = lensing.main(simetria=False, **opciones)
        np.testing.assert_array_equal(orbital.status == STATUS_HORIZON, captura)
        np.testing.assert_array_equal(orbital.status, general.status)
        posicion, direccion = RayTracingRenderer.escapes(general)
        np.testing.assert_allclose(orbital.direccion, direccion, atol=1e-5, rtol=0.)
        np.testing.assert_allclose(orbital.posicion, posicion, atol=1e-3, rtol=0.)
        cuerda = np.linalg.norm(orbital.direccion - direccion, axis=1)
        error = np.degrees(2*np.arcsin(cuerda/2)) * 3600
        print(f"Error angular máximo = {error.max():.4g} arcsec")

    # La radial central atraviesa el origen regular y llega justo al plano.
    for fondo in ("grilla", "grilla_esferica"):
        imagen, rayos = lensing.main(metrica="minkowski", fondo=fondo, resolucion=(41, 31),
                                      ss=1, show=False, animar=False)
        np.testing.assert_array_equal(rayos.status, STATUS_ESCAPE)
        np.testing.assert_array_equal(imagen[..., 0], imagen[..., 1])
        np.testing.assert_array_equal(imagen[..., 0], imagen[..., 2])
        assert imagen[15, 20, 0] > 0
        assert (rayos.posicion is None) == (fondo == "grilla_esferica")


def casos_embedding():
    """Configuraciones de prueba. Los límites quedan fuera de los horizontes."""
    from Metricas.de_sitter import DeSitter
    from Metricas.FLRW import FLRW
    from Metricas.hayward import Hayward
    from Metricas.kerr import Kerr
    from Metricas.minkowski import Minkowski
    from Metricas.reissner_nordstrom import ReissnerNordstrom

    # TODO README — One spacetime, three spatial geometries
    # Comparar las foliaciones de de Sitter con k = +1, 0, -1 para un mismo H.
    # Usar cosh(Ht)/H, exp(Ht) y sinh(Ht)/H y verificar R(4) = 12 H² = 4 Λ.
    flrw = FLRW(k=1, a=lambda t: 1 + t / 10)

    # Cada condición especifica (posición, velocidad, límite del parámetro).
    def ecuatorial(r, vr, vphi, limite):
        return (0, r, np.pi/2, 0), (1, vr, 0, vphi), limite

    orbita = ecuatorial(12, -0.045, 0.026, 320)
    rayo = ecuatorial(13.5, -0.85, 0.0285, 65)
    paso = ecuatorial(12, -0.65, 0.026, 65)
    # nombre, métrica, dominio radial, potencia, geodésica temporal, rayo
    return {
        "sch": ("Schwarzschild", Schwarzschild(1.), (2.001, 15), 4, orbita, rayo),
        "kerr": ("Kerr · a = 0.9", Kerr(1., 0.9), (1 + np.sqrt(0.19) + 0.001, 15), 4, orbita, rayo),
        "rn": ("Reissner–Nordström · Q = 0.8", ReissnerNordstrom(1., 0.8), (1.601, 15), 4, orbita, rayo),
        "hay": ("Hayward · ℓ = 0.6", Hayward(1., 0.6), (1.77125, 15), 4, orbita, rayo),
        "regular": ("Hayward · ℓ = 1", Hayward(1., 1.), (0.001, 15), 1, orbita, rayo),
        "ds": ("de Sitter · Λ = 0.006", DeSitter(0.006), (0.001, 15), 1, paso, rayo),
        "flrw": ("FLRW · k = 1 · a(t) = 1 + t/10\nProyección sobre t = 0", flrw, (0.001, 0.9), 1,
                 ecuatorial(0.7, -0.4, 0.45, 6), ecuatorial(0.7, -0.6, -0.4, 6)),
        "ads": ("Anti-de Sitter · Λ = −0.006", DeSitter(-0.006), None, 1, paso, rayo),
        "mink": ("Minkowski · cartesianas", Minkowski(), None, 1,
                 ((0, -8, -5, 0), (1, 0.8, 0.4, 0), 20),
                 ((0, -8, 4, 0), (1, 1, -0.35, 0), 16)),
    }


def probar_geodesicas(metrica, temporal, rayo, *, dominio=None, power=1):
    """Integra en (t, x1, x2, x3). Un dominio pide un embedding ecuatorial (r, phi)."""
    from Plots.Embedding._common import limite_radial
    from Solver.invariantes import Condiciones
    from Solver.solver import SolverGeodesica
    from Visualizador.embedding import Embedding
    from Visualizador.escena import EscenaEmbedding

    solver = SolverGeodesica(metrica)
    condiciones = Condiciones(metrica)
    escena = None
    eventos = None
    if dominio is not None:
        rmin, rmax = dominio
        eventos = (limite_radial(rmin, -1), limite_radial(rmax, +1))
        embedding = Embedding(metrica, fijas={0: 0., 2: np.pi/2})
        escena = EscenaEmbedding(embedding, rmin, rmax, nq=120, nphi=72,
                                 power=power, cmap="magma_r")
        X, Y, Z = escena.build_surface()
        if X.shape != (120, 72) or not np.isfinite([X, Y, Z]).all():
            raise ValueError("Superficie inválida.")
        if isinstance(metrica, Schwarzschild):
            M = metrica.params["M"]
            ref = np.sqrt(8*M) * (np.sqrt(X[:, 0]-2*M) - np.sqrt(rmin-2*M))
            np.testing.assert_allclose(Z[:, 0], ref, atol=0.001 * ref[-1], rtol=0.)

    trazas = []
    for tipo, inicial, nombre, color in (
        ("timelike", temporal, "Temporal", "#64ebff"),
        ("null", rayo, "Nula", "#ffce65"),
    ):
        x0, u, limite = inicial
        u0 = condiciones.normalizar(x0, u, tipo=tipo, signo=+1)
        sol = solver.resolver(x0, u0, (0., limite), eventos=eventos,
                              rtol=RTOL, atol=ATOL, max_step=limite/240)
        if not sol.success or not np.isfinite(sol.y).all():
            raise RuntimeError(f"{type(metrica).__name__} ({tipo}): {sol.message}")
        normas = np.array([condiciones.normalizacion(y[:4], y[4:]) for y in sol.y.T])
        error = np.max(np.abs(normas - condiciones.TIPOS[tipo]))
        if error > 1e-6 or not np.isfinite(error):
            raise AssertionError(f"Error en la norma de {tipo}: {error:.2e}")
        if escena is not None:
            np.testing.assert_allclose(sol.y[2], np.pi/2, atol=1e-9, rtol=0.)
            geo = escena.add_geodesica(sol, nombre=nombre, color=color, linewidth=1.7,
                                      particle_size=9)
            np.testing.assert_array_equal(geo.parametro, sol.t)
            rho, z = embedding.profile(np.clip(sol.y[1], rmin, rmax))
            np.testing.assert_allclose(np.hypot(geo.x, geo.y), rho, atol=1e-11)
            np.testing.assert_allclose(geo.z, z, atol=1e-11)
        trazas.append((sol, nombre, color))
        print(f"  {tipo:8}  muestras={len(sol.t):3}  evento={sol.status == 1}  error norma={error:.2e}")
    return escena, trazas


def comparar_embedding(caso="todos", animar=False):
    """Compara superficies y trayectorias sin guardar imágenes ni videos."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from Metricas.minkowski import Minkowski

    casos = casos_embedding()
    if caso != "todos":
        casos = {caso: casos[caso]}
    if animar and (len(casos) != 1 or casos[caso][2] is None):
        raise ValueError("Para animar elegí sch, kerr, rn, hay, regular, ds o flrw.")

    n = 3 if len(casos) > 1 else 1
    fondo = "#0b101b"
    fig = plt.figure(figsize=(14, 11) if n == 3 else (9, 8), facecolor=fondo)
    fig.subplots_adjust(left=.02, right=.98, top=.91, bottom=.035, wspace=.03, hspace=.12)
    leyenda = []
    for i, (titulo, metrica, dominio, power, temporal, rayo) in enumerate(casos.values(), 1):
        print(type(metrica).__name__, metrica.params)
        escena, trazas = probar_geodesicas(metrica, temporal, rayo, dominio=dominio, power=power)
        if not leyenda:
            leyenda = [Line2D([], [], color=c, lw=2, label=nombre) for _, nombre, c in trazas]
        ax = fig.add_subplot(n, n, i, projection="3d" if escena else None, facecolor=fondo)
        if escena:
            escena.ensure_axes(ax)
            opciones = dict(title=None, show=False, show_legend=False, surface_alpha=.60,
                            elev=36, azim=20)
            if animar:
                # La figura mantiene viva la animación hasta cerrar la ventana.
                fig.animacion = escena.animate(frames=480, interval=30, **opciones)
            else:
                escena.draw(**opciones)
            ax.set_box_aspect([max(np.ptp(v), 1e-10) for v in escena.build_surface()], zoom=1.29)
        else:
            for sol, _, color in trazas:
                if isinstance(metrica, Minkowski):
                    x, y = sol.y[1:3]
                else:
                    r, phi = sol.y[[1, 3]]
                    x, y = r*np.cos(phi), r*np.sin(phi)
                ax.plot(x, y, color=color, lw=1.7)
                ax.scatter(x[0], y[0], s=14, c=color)
            ax.set_aspect("equal")
            ax.margins(.18)
            titulo += "\nProyección en coordenadas"
        ax.set_axis_off()
        ax.set_title(titulo, color="#edf2ff", fontsize=12, pad=1)
    fig.legend(handles=leyenda, loc="upper center", ncol=2, frameon=False,
               labelcolor="white", fontsize=12)
    return fig


if __name__ == "__main__":
    if len(sys.argv) == 1:
        prueba_raytracing()
    else:
        import argparse
        parser = argparse.ArgumentParser()
        grupo = parser.add_mutually_exclusive_group(required=True)
        grupo.add_argument("--embedding", nargs="?", const="todos",
                           choices=["todos", *casos_embedding()])
        grupo.add_argument("--raytracing", type=int, nargs="?", const=96, metavar="N")
        parser.add_argument("--repeticiones", type=int, default=1)
        parser.add_argument("--animar", action="store_true")
        args = parser.parse_args()
        if args.raytracing is not None:
            if args.animar:
                parser.error("--animar requiere --embedding")
            prueba_raytracing(args.raytracing, args.repeticiones)
        else:
            import matplotlib.pyplot as plt
            comparar_embedding(args.embedding, args.animar)
            plt.show()
