from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.colors import to_rgba
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.interpolate import CubicSpline

from Metricas.kerr import Kerr
from Solver.invariantes import Condiciones
from Solver.solver import SolverGeodesica
from Visualizador.escena import EscenaEmbedding
from Plots.Embedding._common import finalizar, FPS, BLIT, limite_radial


class ProyeccionKerr:
    """Coordenadas cartesianas oblatas. La superficie central es el horizonte."""

    def __init__(self, metrica):
        self.metrica = metrica
        self.a = metrica.params["a"]

    def xyz(self, r, theta, phi):
        rho = np.sqrt(r**2 + self.a**2) * np.sin(theta)
        return rho*np.cos(phi), rho*np.sin(phi), r*np.cos(theta)

    def surface(self, qmin, qmax, *, nq, nphi, power):
        theta = np.linspace(qmin, qmax, nq)
        phi = np.linspace(0., 2*np.pi, nphi)
        theta, phi = np.meshgrid(theta, phi, indexing="ij")
        return self.xyz(1 + np.sqrt(1-self.a**2), theta, phi)

    def project(self, resultado, *, return_mask=False):
        xyz = self.xyz(*resultado.y[1:4])
        if return_mask:
            return (*xyz, np.ones(len(resultado.t), dtype=bool))
        return xyz


def velocidad_orbital(metrica, x0):
    """Cuadrivelocidad para una órbita esférica en el retorno polar o el ecuador."""
    _, r, theta, _ = x0
    _, radio, polar, _ = metrica.coords
    g = metrica.g

    def dr(i, j):
        if g[i, j] == 0:
            return 0.
        return float(g[i, j].diff(radio).subs({radio: r, polar: theta}))

    # u^r = u^theta = 0. Elegir Omega para que du^r/dtau = 0.
    A, B, C = dr(0, 0), dr(0, 3), dr(3, 3)
    omega = (-B + np.sqrt(B*B - A*C)) / C
    u0 = np.array([1., 0., 0., omega])
    norma = Condiciones(metrica).normalizacion(x0, u0)
    if not norma < 0:
        raise ValueError("La condición inicial no es temporal.")
    return u0 / np.sqrt(-norma)


def orbita(metrica, r, theta, ciclos, *, solver=None, informar=True):
    """Órbita temporal a radio constante. Inicio en el retorno polar norte."""
    if not 0 < theta < np.pi/2 or not isinstance(ciclos, int) or ciclos < 1:
        raise ValueError("Se requiere un ángulo polar entre 0 y 90 grados y un número entero positivo de ciclos.")
    x0 = np.array([0., r, theta, 0.])
    u0 = velocidad_orbital(metrica, x0)

    def ascendente(tau, y):
        return y[2] - np.pi/2

    ascendente.direction = -1
    limite = (ciclos+2)*2*np.pi*r**1.5
    if solver is None:
        solver = SolverGeodesica(metrica)
    sol = solver.resolver(x0, u0, (0., limite), eventos=ascendente, rtol=1e-11, atol=1e-13, max_step=2*np.pi*r**1.5/120)
    if not sol.success or len(sol.t_events[0]) < ciclos+1:
        raise RuntimeError("No se completaron los ciclos polares.")
    nodos = sol.y_events[0][:ciclos+1]
    avance = np.degrees(np.diff(nodos[:, 3]) - 2*np.pi)
    if informar:
        print(f"Avance del nodo por ciclo polar = {avance.mean():.6f}°")

    # Recortar entre cruces ascendentes incluyendo los extremos interpolados.
    t0, t1 = sol.t_events[0][[0, ciclos]]
    dentro = (sol.t > t0) & (sol.t < t1)
    sol.t = np.r_[t0, sol.t[dentro], t1]
    sol.y = np.column_stack((nodos[0], sol.y[:, dentro], nodos[-1]))
    if np.max(np.abs(sol.y[1] - r)) > 1e-6:
        raise RuntimeError("La órbita se alejó del radio elegido.")
    return sol


def isco(a):
    """Órbitas circulares ecuatoriales con velocidad angular positiva."""
    z1 = 1 + np.cbrt(1-a*a) * (np.cbrt(1+a) + np.cbrt(1-a))
    z2 = np.sqrt(3*a*a + z1*z1)
    return 3 + z2 - np.sign(a)*np.sqrt((3-z1)*(3+z1+2*z2))


def transito(solver, condiciones, r_max, apertura, salida, j, n):
    """Geodésica entrante. El primer corte radial determina el destino."""
    a = condiciones.metrica.params["a"]
    ri = isco(a)
    rh = 1 + np.sqrt(1-a*a)
    corte = rh + min(.03, .1*(ri-rh))
    f = (j + .5)/n
    # En el ecuador p_theta = r^2 u^theta. Inclinaciones pequeñas.
    ptheta = (-1)**j * (.2 + .6*f)*np.sin(np.deg2rad(apertura))

    def coef(r):
        return -1+2/r, -2*a/r, r*r+a*a+2*a*a/r, r*r-2*r+a*a

    if salida:
        # Dispersión. Elegir un periastro entre el marginalmente ligado y el ISCO.
        rmb = (1 + np.sqrt(1-a))**2
        rp = rmb + (.2 + .6*f)*(ri-rmb)
        energia = 1.001 + .009*f
        gtt, gtp, gpp, delta = coef(rp)
        b = 1 + (ptheta/rp)**2
        # u^r(rp) = 0. Raíz racionalizada para evitar dividir por g_tt.
        L = (gpp*energia**2 - delta*b) / (-gtp*energia + np.sqrt(delta*(energia**2 + gtt*b)))
        r = ri + min(.8*ri, r_max-ri)*(.35 + .55*f)
        gtt, gtp, gpp, delta = coef(r)
        ut = (gpp*energia + gtp*L)/delta
        uphi = -(gtp*energia + gtt*L)/delta
        ur = -np.sqrt(delta*(energia*ut - L*uphi - 1 - (ptheta/r)**2))/r
    else:
        # Cerca del ISCO, con un momento angular apenas inferior al circular marginal.
        r = ri + min(r_max-ri, .35*ri)*(.25 + .7*f)
        Lisco = 2/(3*np.sqrt(3))*(1 + 2*np.sqrt(3*ri-2))
        L = Lisco*(.998 - .018*f)
        _, gtp, gpp, delta = coef(r)
        ur = -(.003 + .012*f)*np.sqrt(delta)/r
        ut = np.sqrt((gpp*(1 + (ptheta/r)**2 + (r*ur)**2/delta) + L*L)/delta)
        uphi = (L - gtp*ut)/gpp

    x = np.array([0., r, np.pi/2, 0.])
    u = np.array([ut, ur, ptheta/r**2, uphi])
    if not condiciones.validar(x, u)["cumple"] or not (ur < 0 and ut > 0):
        raise ValueError("Condición inicial de tránsito inválida.")
    eventos = (limite_radial(corte, -1), limite_radial(r_max, 1))
    sol = solver.resolver(x, u, (0., 12*r_max**1.5), eventos=eventos, rtol=1e-10, atol=1e-12, max_step=.5)
    if (not len(sol.t_events[int(salida)]) or np.min(sol.y[1]) >= ri or not np.all(np.diff(sol.y[0]) > 0)):
        raise RuntimeError("La trayectoria no llegó al corte esperado.")
    return sol


def preparar_particulas(metrica, r_min, r_max, apertura, anillos, cantidad, semilla, caen=6, salen=2):
    """Un ciclo por anillo y hasta ocho trayectorias abiertas reutilizables."""
    a = metrica.params["a"]
    ri = isco(a)
    if r_min is None:
        r_min = ri
    ligadas = cantidad - caen - salen
    if not (0 < apertura < 90 and 1 <= anillos <= ligadas and ri <= r_min < r_max and caen >= 0 and salen >= 0):
        raise ValueError("Revisá los radios, apertura y cantidades de partículas.")

    rng = np.random.default_rng(semilla)
    solver = SolverGeodesica(metrica)
    condiciones = Condiciones(metrica)
    proyeccion = ProyeccionKerr(metrica)

    # Primer anillo ecuatorial exactamente en el borde. El resto se inclina.
    u = np.arange(anillos)/anillos
    radios = r_min + (r_max - r_min)*u
    perfil = 4*u*(1-u)
    altura = np.sqrt(r_min*r_max)*np.sin(np.deg2rad(apertura))
    amplitud = (.2 + .8*rng.random(anillos)) * altura * np.sqrt(perfil)
    latitudes = np.arcsin(amplitud/radios)
    pesos = radios*(.3 + .7*perfil)*np.minimum(1., 5*u)
    # Reservar un punto por anillo y distribuir el resto según los pesos.
    grupo = [np.arange(anillos), rng.choice(anillos, ligadas-anillos, p=pesos/pesos.sum())]
    muestras = 512
    plantillas = anillos + min(caen, 4) + min(salen, 4)
    tabla = np.empty((plantillas, muestras+1, 3))
    duraciones = np.empty(plantillas)

    def guardar(indice, sol):
        t = sol.y[0]
        duraciones[indice] = t[-1] - t[0]
        datos = sol.y[1:4].T.copy()
        datos[:, 2] -= datos[0, 2]
        tabla[indice] = CubicSpline(t, datos)(np.linspace(t[0], t[-1], muestras+1))

    # En el ecuador no hay cruces polares para delimitar el ciclo de orbita().
    duraciones[0] = 2*np.pi*(r_min**1.5 + a)
    tabla[0, :, 0] = r_min
    tabla[0, :, 1] = np.pi/2
    tabla[0, :, 2] = np.linspace(0., 2*np.pi, muestras+1)
    for j in range(1, anillos):
        r, lat = radios[j], latitudes[j]
        guardar(j, orbita(metrica, r, np.pi/2-lat, 1, solver=solver, informar=False))

    indice = anillos
    for salida, numero in ((False, caen), (True, salen)):
        if numero:
            n = min(4, numero)
            grupo.append(indice + np.arange(numero) % n)
            for j in range(n):
                guardar(indice+j, transito(solver, condiciones, r_max, apertura, salida, j, n))
            indice += n

    grupo = np.concatenate(grupo)
    fase = rng.random(cantidad)
    # Al abrir la escena, todas las que se van a dispersar siguen entrando.
    if salen:
        periastro = tabla[grupo[-salen:], :, 0].argmin(axis=1)
        fase[-salen:] *= .9*periastro/muestras
    nodo = rng.uniform(0., 2*np.pi, cantidad)
    periodo = duraciones[grupo]
    avance = tabla[grupo, -1, 2]
    # Para cada reemplazo se elige otro azimut. El resto conserva su precesión.
    avance[ligadas:] = np.pi*(3-np.sqrt(5))

    def posiciones(t):
        ciclos, fraccion = np.divmod(fase + t/periodo, 1.)
        indice = fraccion*muestras
        k = indice.astype(int)
        w = (indice-k)[:, None]
        r, theta, phi = ((1-w)*tabla[grupo, k] + w*tabla[grupo, k+1]).T
        return proyeccion.xyz(r, theta, phi + ciclos*avance + nodo)

    return posiciones


def ocultar(xyz, vista, ejes, superficie=False):
    """Ocultación por el esferoide central en proyección ortográfica."""
    p = np.asarray(xyz)
    v = vista / ejes
    q = p / ejes[:, None]
    profundidad = np.einsum("i,ij->j", v, q)
    detras = profundidad < 0.
    if not superficie:
        detras &= np.sum(q*q, axis=0) - profundidad**2 / (v @ v) < 1.
    return np.where(detras, np.nan, p)


def malla_horizonte(escena, ax, rotar):
    """Meridianos grises sobre negro. Su giro representa Omega_H, en unidades M=1."""
    a = escena.embedding.a
    rh = 1 + np.sqrt(1-a*a)
    omega = a/(2*rh) if rotar else 0.
    xyz = np.array(escena.build_surface())
    # Separar las líneas con NaN para actualizar toda la malla en una llamada.
    lineas = [*xyz[:, 8:-1:8, :].transpose(1, 0, 2), *xyz[:, :, 15:-1:15].transpose(2, 0, 1)]
    separador = np.full((3, 1), np.nan)
    malla = np.hstack([np.hstack((linea, separador)) for linea in lineas])
    meridiano = xyz[:, :, 0]
    gris, = ax.plot([], [], [], color="0.45", linewidth=.65)
    marca, = ax.plot([], [], [], color="0.9", linewidth=1.)

    def actualizar(t, vista, ejes):
        c, s = np.cos(omega*t), np.sin(omega*t)
        giro = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        for linea, puntos in ((gris, malla), (marca, meridiano)):
            linea.set_data_3d(*ocultar(giro @ puntos, vista, ejes, superficie=True))
        return gris, marca

    return actualizar


def presentar(escena, nombre, radio, tiempos, *, ani, rotar, save, show, particulas=None, duracion_estela=None):
    fig, ax = escena.ensure_axes()
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
    ax.set_axis_off()
    ax.set_proj_type("ortho")
    ax.view_init(elev=18, azim=-55)
    a = escena.embedding.a
    limite = 1.05*np.hypot(radio, a)
    ax.set(xlim=(-limite, limite), ylim=(-limite, limite), zlim=(-limite, limite))
    ax.set_box_aspect((1, 1, 1), zoom=1.45)
    fig.subplots_adjust(0, 0, 1, 1)

    rh = 1 + np.sqrt(1-a*a)
    ejes = np.array([np.hypot(rh, a), np.hypot(rh, a), rh])
    horizonte = malla_horizonte(escena, ax, rotar)
    blit = ani and BLIT and not save and fig.canvas.supports_blit
    con_estela = ani and duracion_estela is not None
    if con_estela:
        # La grilla temporal es uniforme. Reutilizar el mismo gradiente en cada cuadro.
        edades = tiempos - tiempos[0]
        longitud = np.searchsorted(edades, duracion_estela)
        # Matplotlib proyecta cada tramo por separado. Agrupar cuatro pasos por color.
        pasos = 4
        opacidad = 1 - (edades[:longitud:pasos]/duracion_estela)**2

    trazas = []
    for geo in escena.geodesicas:
        if con_estela:
            colores = np.tile(to_rgba(geo.color), (len(opacidad), 1))
            colores[:, 3] = opacidad
            linea = Line3DCollection([], colors=colores, linewidths=geo.linewidth)
            ax.add_collection3d(linea)
        else:
            linea, = ax.plot([], [], [], color=geo.color, linewidth=geo.linewidth)
        punto, = ax.plot([], [], [], "o", color=geo.color, markersize=4, markeredgecolor="white", markeredgewidth=.7, zorder=5)
        t = geo.resultado.y[0] - geo.resultado.y[0, 0]
        xyz = escena._interpolar_geodesica(t, geo.x, geo.y, geo.z, tiempos)
        trazas.append((linea, punto, np.asarray(xyz)))

    if particulas is not None:
        nube, = ax.plot([], [], [], ".", color="#65E6FF", markersize=2, alpha=.8)

    def actualizar(i):
        el, az = np.deg2rad([ax.elev, ax.azim])
        vista = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
        artistas = list(horizonte(tiempos[i], vista, ejes))
        if particulas is not None:
            nube.set_data_3d(*ocultar(particulas(tiempos[i]), vista, ejes))
            artistas.append(nube)
        for linea, punto, xyz in trazas:
            inicio = max(0, i-longitud) if con_estela else 0
            visible = ocultar(xyz[:, inicio:i+1], vista, ejes)
            if con_estela:
                puntos = visible.T[::-1]
                linea.set_segments([puntos[j:j+pasos+1] for j in range(0, len(puntos)-1, pasos)])
                # Con blit, Axes3D no reproyecta las colecciones en cada cuadro.
                if blit and i:
                    linea.do_3d_projection()
            else:
                linea.set_data_3d(*visible)
            punto.set_data_3d(*visible[:, -1:])
            artistas.extend((linea, punto))
        return artistas

    anim = None
    if ani:
        anim = FuncAnimation(fig, actualizar, frames=len(tiempos), interval=1000/FPS,
                             blit=blit, cache_frame_data=False)
    else:
        actualizar(len(tiempos)-1)

        def al_rotar(event):
            if event.inaxes is ax and event.button is not None:
                actualizar(len(tiempos)-1)
                fig.canvas.draw_idle()

        fig.canvas.mpl_connect("motion_notify_event", al_rotar)
    return finalizar(fig, nombre, anim=anim, save=save, show=show and not save)


def crear_escena(a):
    if not -1 < a < 1:
        raise ValueError("Se requiere |a| < 1.")
    return EscenaEmbedding(ProyeccionKerr(Kerr(M=1., a=a)), 0., np.pi, nq=49, nphi=121, figsize=(9, 7))


def main(a=0.9, r=7., inclinacion=10., ciclos=6, ani=True, save=False, show=True, rotar=True,
         estela=1.5):
    """Compara dos órbitas al mismo radio. La estela se mide en ciclos polares."""
    if not np.isfinite(estela) or estela <= 0:
        raise ValueError("La duración de la estela debe ser positiva y finita.")
    escena = crear_escena(a)
    if r <= 1 + np.sqrt(1-a*a):
        raise ValueError("El radio debe estar fuera del horizonte.")
    metrica = escena.embedding.metrica
    solver = SolverGeodesica(metrica)
    inclinada = orbita(metrica, r, np.deg2rad(90-inclinacion), ciclos, solver=solver)
    # Ambas parten del mismo nodo ascendente en phi = 0.
    inclinada.y[3] -= inclinada.y[3, 0]
    duracion = inclinada.y[0, -1] - inclinada.y[0, 0]

    # En la circular ecuatorial u^t es constante y no hay cruces polares.
    x0 = np.array([0., r, np.pi/2, 0.])
    u0 = velocidad_orbital(metrica, x0)
    ecuatorial = solver.resolver(x0, u0, (0., duracion/u0[0]), rtol=1e-11, atol=1e-13, max_step=2*np.pi*r**1.5/120)
    if not ecuatorial.success or np.max(np.abs(ecuatorial.y[1] - r)) > 1e-6:
        raise RuntimeError("No se pudo mantener la órbita circular ecuatorial.")
    escena.add_geodesica(ecuatorial, nombre="Ecuatorial", color="#FF9F40", linewidth=1.5, particle_size=9)
    escena.add_geodesica(inclinada, nombre="Inclinada", color="#65E6FF", linewidth=1.5, particle_size=9)

    tiempos = np.linspace(0., duracion, (160 if ani else 500)*ciclos)
    nombre = "sch_precesion_par" if a == 0 else "kerr_precesion_par"
    return presentar(escena, nombre, r, tiempos, ani=ani, rotar=rotar, save=save, show=show,
                     duracion_estela=estela*duracion/ciclos)


def disco(a=0.9, r_min=None, r_max=15., apertura=7., anillos=24, cantidad=2000, semilla=42, frames=600, dt=.5, ani=True, rotar=True, save=False, show=True, caen=6, salen=2):
    """Partículas de prueba independientes. Las entradas y salidas se reponen."""
    escena = crear_escena(a)
    if frames < 2 or dt <= 0:
        raise ValueError("Revisá los cuadros y el paso temporal.")
    posiciones = preparar_particulas(escena.embedding.metrica, r_min, r_max, apertura, anillos, cantidad, semilla, caen, salen)
    tiempos = np.arange(frames)*dt if ani else np.array([0.])
    return presentar(escena, "kerr_particulas", r_max, tiempos, particulas=posiciones, ani=ani, rotar=rotar, save=save, show=show)


if __name__ == "__main__":
    # main(a=0.9, r=7., inclinacion=10., ciclos=6, estela=1.2, ani=True)
    disco(a=0.9, r_min=None, cantidad=2000, caen=6, salen=2, apertura=7., ani=True, rotar=True)
