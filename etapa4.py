"""El cerebro maneja con pesos puestos a mano.

Uso: python etapa4.py [fuerza] [semilla]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cerebro import crear_entradas, manejar, pensar
from etapa1 import dibujar_pista
from pista import crear_centro
from sensores import medir_sensores


def pesos_a_mano(fuerza):
    """La regla de la etapa 3: girar hacia donde hay más espacio."""
    #                    -60°   -30°    0°   +30°  +60°  vel.  fijo
    volante = [0, -fuerza, 0, fuerza, 0, 0, 0]
    acelerador = [0, 0, 0, 0, 0, 0, 1]
    return np.array(volante + acelerador, dtype=float)


if __name__ == "__main__":
    fuerza = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    semilla = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    centro = crear_centro(np.random.default_rng(semilla))
    pesos = pesos_a_mano(fuerza)

    x, y = centro[0]
    dx, dy = centro[1] - centro[0]
    distancias = medir_sensores(x, y, np.arctan2(dy, dx), centro)
    volante, acelerador = pensar(pesos, crear_entradas(distancias, 0.0))
    print(f"primera decisión: volante {volante:+.2f}, acelerador {acelerador:+.2f}")

    camino, choque = manejar(centro, pesos)
    final = "chocó" if choque else "no chocó"
    print(f"{final} después de {len(camino) - 1} pasos")

    fig, ax = plt.subplots(figsize=(7, 7))
    dibujar_pista(ax, centro)
    ax.plot(*camino.T, color="#2a63d6", linewidth=2)
    if choque:
        ax.plot(*camino[-1], "x", color="red", markersize=12, markeredgewidth=3)
    ax.set_title(f"fuerza {fuerza}: {final}, {len(camino) - 1} pasos")

    salida = Path(__file__).parent / "salidas" / "etapa4.png"
    salida.parent.mkdir(exist_ok=True)
    fig.savefig(salida, dpi=120)
    plt.show()
