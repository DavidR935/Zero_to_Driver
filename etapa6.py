"""Prueba al mejor conductor de la etapa 5 en 50 pistas nuevas.

Uso: python etapa6.py            el conductor que evolucionó
     python etapa6.py mano       la regla puesta a mano en la etapa 4
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from etapa1 import dibujar_pista
from etapa4 import pesos_a_mano
from prueba import contar_completas, crear_pistas_nuevas, evaluar
from simulacion import manejar_todos

if __name__ == "__main__":
    carpeta = Path(__file__).parent / "salidas"
    a_mano = len(sys.argv) > 1 and sys.argv[1] == "mano"
    if a_mano:
        conductor, nombre = pesos_a_mano(1.0), "Regla a mano"
    else:
        archivo = carpeta / "mejor_conductor.npy"
        if not archivo.exists():
            sys.exit("Primero corre etapa5.py para evolucionar un conductor.")
        conductor, nombre = np.load(archivo), "Conductor evolucionado"

    pistas = crear_pistas_nuevas()
    vueltas = evaluar(conductor, pistas)
    completas = contar_completas(vueltas)
    texto = f"{nombre}: completa {completas} de {len(pistas)} pistas nuevas"
    print(texto)

    fig, ejes = plt.subplots(5, 10, figsize=(15, 8))
    for ax, pista, v in zip(ejes.flat, pistas, vueltas):
        _, vivo, caminos = manejar_todos(
            pista, conductor.reshape(1, 14), guardar_caminos=True
        )
        dibujar_pista(ax, pista.centro)
        ax.plot(*caminos[:, 0].T, color="#2a63d6" if v >= 1 else "red", linewidth=1.5)
        if not vivo[0]:
            ax.plot(*caminos[-1, 0], "x", color="red", markersize=8, markeredgewidth=2)
    fig.suptitle(texto)
    fig.tight_layout()
    carpeta.mkdir(exist_ok=True)
    fig.savefig(carpeta / ("etapa6_mano.png" if a_mano else "etapa6.png"), dpi=120)
    plt.show()
