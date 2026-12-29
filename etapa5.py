"""Evoluciona conductores y compara el inicio con el final.

Uso: python etapa5.py [semilla]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from etapa1 import dibujar_pista
from evolucion import evolucionar
from pista import crear_centro
from simulacion import PistaRapida, manejar_todos

N_PISTAS = 4


def avisar(generacion, aptitud):
    completas = np.sum(aptitud >= 1)
    print(
        f"generación {generacion:2d}: el mejor da {aptitud.max():.2f} vueltas, "
        f"{completas:2d} de {len(aptitud)} dan al menos una",
        flush=True,
    )


def dibujar_poblacion(ax, pista, poblacion, titulo):
    vueltas, vivo, caminos = manejar_todos(pista, poblacion, guardar_caminos=True)
    dibujar_pista(ax, pista.centro)
    for k in range(len(poblacion)):
        ax.plot(*caminos[:, k].T, color="#d1450c", alpha=0.25, linewidth=1)
    ax.plot(*caminos[-1, ~vivo].T, "x", color="red", markersize=6)
    ax.set_title(f"{titulo}: {np.sum(vueltas >= 1)} de {len(poblacion)} dan la vuelta")


if __name__ == "__main__":
    semilla = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    rng = np.random.default_rng(semilla)
    pistas = [PistaRapida(crear_centro(rng)) for _ in range(N_PISTAS)]
    primera, ultima, mejores = evolucionar(pistas, rng, avisar=avisar)

    carpeta = Path(__file__).parent / "salidas"
    carpeta.mkdir(exist_ok=True)
    np.save(carpeta / "mejor_conductor.npy", ultima[0])

    fig, ejes = plt.subplots(1, 3, figsize=(16, 5))
    dibujar_poblacion(ejes[0], pistas[0], primera, "Generación 0")
    dibujar_poblacion(ejes[1], pistas[0], ultima, f"Generación {len(mejores) - 1}")
    ejes[2].plot(mejores, color="#2a63d6", linewidth=2)
    ejes[2].set_title("El mejor coche de cada generación")
    ejes[2].set_xlabel("generación")
    ejes[2].set_ylabel("vueltas, promedio de 4 pistas")
    ejes[2].set_ylim(bottom=0)
    ejes[2].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(carpeta / "etapa5.png", dpi=120)
    plt.show()
