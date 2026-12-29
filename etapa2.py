"""Un coche con el volante fijo. Uso: python etapa2.py [giro] [semilla]"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from coche import simular
from etapa1 import dibujar_pista
from pista import crear_centro

if __name__ == "__main__":
    giro = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    semilla = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    centro = crear_centro(np.random.default_rng(semilla))
    camino, choque = simular(centro, giro)

    fig, ax = plt.subplots(figsize=(7, 7))
    dibujar_pista(ax, centro)
    ax.plot(*camino.T, color="#2a63d6", linewidth=2)
    if choque:
        ax.plot(*camino[-1], "x", color="red", markersize=12, markeredgewidth=3)
    ax.set_xlim(-15, 15)
    ax.set_ylim(-15, 15)
    final = "chocó" if choque else "no chocó"
    ax.set_title(f"giro {giro}: {final}, {len(camino) - 1} pasos")

    salida = Path(__file__).parent / "salidas" / "etapa2.png"
    salida.parent.mkdir(exist_ok=True)
    fig.savefig(salida, dpi=120)
    print(f"{final} después de {len(camino) - 1} pasos")
    plt.show()
