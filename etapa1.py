"""Dibuja 4 pistas aleatorias. Uso: python etapa1.py [semilla]"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pista import bordes, crear_centro


def dibujar_pista(ax, centro):
    interior, exterior = bordes(centro)
    ax.fill(*exterior.T, color="#e6e3d8")
    ax.fill(*interior.T, color="white")
    for borde in (interior, exterior):
        cerrado = np.vstack([borde, borde[:1]])
        ax.plot(*cerrado.T, color="black", linewidth=1)
    ax.plot(*centro[0], "o", color="#d1450c")  # punto de salida
    ax.set_aspect("equal")
    ax.axis("off")


if __name__ == "__main__":
    semilla = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    rng = np.random.default_rng(semilla)
    fig, ejes = plt.subplots(1, 4, figsize=(14, 4))
    for ax in ejes:
        dibujar_pista(ax, crear_centro(rng))
    fig.suptitle(f"4 pistas con la semilla {semilla}")
    salida = Path(__file__).parent / "salidas" / "etapa1.png"
    salida.parent.mkdir(exist_ok=True)
    fig.savefig(salida, dpi=120)
    print(f"Imagen guardada en {salida}")
    plt.show()
