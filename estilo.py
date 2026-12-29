"""Cómo se ve el proyecto: una pista de noche, con los sensores como faros.

Un solo color para los coches, rojo solo para los choques y ámbar solo para
los sensores. Todo lo demás va en grises.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba

from pista import bordes
from sensores import ALCANCE, ANGULOS
from simulacion import manejar_todos

FONDO = "#0d1117"
ASFALTO = "#21262e"
BORDE = "#5c6672"
TEXTO = "#e8edf2"
TEXTO_SUAVE = "#8f9ba8"
COCHE = "#4cc3f0"
CHOQUE = "#ff5d4a"
FARO = "#ffc857"

ESTELA = 45  # pasos de camino que se ven detrás de cada coche

plt.rcParams.update({
    "font.family": ["Bahnschrift", "DejaVu Sans"],
    "figure.facecolor": FONDO,
    "savefig.facecolor": FONDO,
    "axes.facecolor": FONDO,
    "text.color": TEXTO,
    "axes.labelcolor": TEXTO_SUAVE,
    "axes.edgecolor": BORDE,
    "xtick.color": TEXTO_SUAVE,
    "ytick.color": TEXTO_SUAVE,
})


def dibujar_pista_noche(ax, centro):
    interior, exterior = bordes(centro)
    ax.fill(*exterior.T, color=ASFALTO, linewidth=0)
    ax.fill(*interior.T, color=FONDO, linewidth=0)
    for borde in (interior, exterior):
        ax.plot(*np.vstack([borde, borde[:1]]).T, color=BORDE, linewidth=1.1)
    cerrado = np.vstack([centro, centro[:1]])
    ax.plot(*cerrado.T, color=BORDE, linewidth=0.7, alpha=0.45, linestyle=(0, (6, 8)))
    # Línea de salida, de borde a borde.
    ax.plot(*np.array([interior[0], exterior[0]]).T, color=TEXTO, linewidth=1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.margins(0.03)


class Carrera:
    """Una pista con sus coches, que se puede dibujar en cualquier paso."""

    def __init__(self, ax, pista, poblacion, pasos, faros=False, tamano=5.0):
        self.pista = pista
        self.faros = faros
        self.vueltas, self.vivo, caminos = manejar_todos(
            pista, poblacion, pasos=pasos, guardar_caminos=True
        )
        # Si todos chocan antes, se quedan donde estaban hasta el final.
        faltan = pasos + 1 - len(caminos)
        self.caminos = np.concatenate([caminos, np.repeat(caminos[-1:], faltan, axis=0)])
        # Paso en que chocó cada coche; infinito si no chocó.
        quieto = np.all(self.caminos == self.caminos[-1], axis=2).argmax(axis=0)
        self.choque = np.where(self.vivo, np.inf, quieto)

        dibujar_pista_noche(ax, pista.centro)
        self.luz = LineCollection([], zorder=2)
        self.estelas = LineCollection([], zorder=3, capstyle="butt")
        ax.add_collection(self.luz, autolim=False)
        ax.add_collection(self.estelas, autolim=False)
        punto = {"linestyle": "", "zorder": 5}
        self.halo = ax.plot([], [], "o", color=COCHE, alpha=0.18,
                            markersize=tamano * 2.2, markeredgewidth=0, **punto)[0]
        self.coches = ax.plot([], [], "o", color=COCHE, markersize=tamano,
                              markeredgecolor=FONDO, markeredgewidth=0.6, **punto)[0]
        self.cruces = ax.plot([], [], "x", color=CHOQUE, markersize=tamano * 1.3,
                              markeredgewidth=1.8, **punto)[0]

    def chocados(self, paso):
        return self.choque <= paso

    def mostrar(self, paso):
        choco = self.chocados(paso)
        ahora = self.caminos[paso]
        for puntos in (self.halo, self.coches):
            puntos.set_data(*ahora[~choco].T)
        self.cruces.set_data(*ahora[choco].T)

        # La estela se desvanece hacia atrás.
        tramo = self.caminos[max(0, paso - ESTELA) : paso + 1]
        if len(tramo) > 1:
            segmentos = np.stack([tramo[:-1], tramo[1:]], axis=2)
            n_tramos, n_coches = segmentos.shape[:2]
            fuerza = 0.75 if n_coches == 1 else 0.3
            colores = np.tile(to_rgba(COCHE), (n_tramos, n_coches, 1))
            colores[..., 3] = fuerza * np.linspace(0, 1, n_tramos)[:, None] ** 1.5
            self.estelas.set_segments(segmentos.reshape(-1, 2, 2))
            self.estelas.set_color(colores.reshape(-1, 4))
            self.estelas.set_linewidth(2.4 if n_coches == 1 else 1.3)
        if self.faros:
            self._mostrar_faros(paso, choco)

    def _mostrar_faros(self, paso, choco):
        """Los 5 sensores del primer coche, medidos en ese momento."""
        if choco[0]:
            self.luz.set_segments([])
            return
        x, y = self.caminos[paso, 0]
        # El coche mira hacia donde se movió la última vez.
        camino = self.caminos[: paso + 1, 0]
        movio = np.flatnonzero(np.any(np.diff(camino, axis=0) != 0, axis=1))
        centro = self.pista.centro
        dx, dy = (
            camino[movio[-1] + 1] - camino[movio[-1]] if len(movio) else centro[1] - centro[0]
        )
        angulo = np.arctan2(dy, dx)
        distancias = self.pista.medir(np.array([x]), np.array([y]), np.array([angulo]))[0]
        direccion = angulo + ANGULOS
        fin = np.column_stack([
            x + distancias * ALCANCE * np.cos(direccion),
            y + distancias * ALCANCE * np.sin(direccion),
        ])
        self.luz.set_segments([[(x, y), f] for f in fin])
        self.luz.set_color(to_rgba(FARO, 0.75))
        self.luz.set_linewidth(1.4)


def guardar_gif(fig, dibujar, pasos, archivo, cada=4, fps=20, pausa=24, dpi=100):
    """Guarda un GIF: un cuadro cada `cada` pasos y una pausa al final."""
    cuadros = list(range(0, pasos + 1, cada)) + [pasos] * pausa
    archivo.parent.mkdir(exist_ok=True)
    FuncAnimation(fig, dibujar, frames=cuadros).save(
        archivo, writer=PillowWriter(fps=fps), dpi=dpi
    )
    plt.close(fig)
    print(f"{archivo.name}: {archivo.stat().st_size / 1e6:.1f} MB", flush=True)
