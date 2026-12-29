"""Dibuja lo que ve el coche. Uso: python etapa3.py [punto] [semilla]

`punto` va de 0 a 299 y dice en qué parte de la pista está el coche.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from coche import avanzar
from etapa1 import dibujar_pista
from pista import crear_centro
from sensores import ANGULOS, medir_sensores

if __name__ == "__main__":
    punto = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    semilla = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    centro = crear_centro(np.random.default_rng(semilla))
    x, y = centro[punto % len(centro)]
    dx, dy = centro[(punto + 1) % len(centro)] - centro[punto % len(centro)]
    angulo = np.arctan2(dy, dx)
    distancias = medir_sensores(x, y, angulo, centro)

    fig, ax = plt.subplots(figsize=(7, 7))
    dibujar_pista(ax, centro)
    for a, distancia in zip(ANGULOS, distancias):
        fin_x, fin_y = avanzar(x, y, angulo + a, distancia)
        ax.plot([x, fin_x], [y, fin_y], color="#c98a00", linewidth=2)
        print(f"sensor {np.degrees(a):+4.0f}°: {distancia:.1f}")
    ax.plot(x, y, "o", color="black", markersize=9)
    ax.set_title(f"Lo que ve el coche en el punto {punto}")

    salida = Path(__file__).parent / "salidas" / "etapa3.png"
    salida.parent.mkdir(exist_ok=True)
    fig.savefig(salida, dpi=120)
    plt.show()
