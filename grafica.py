"""La gráfica del experimento, a partir de resultados/experimento.csv.

Uso: python grafica.py
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from estilo import BORDE, COCHE, FONDO, TEXTO, TEXTO_SUAVE

CARPETA = Path(__file__).parent / "resultados"
NOMBRES = {
    "sin castigo": "Solo llegar lejos",
    "con castigo": "+ castigo por acercarse",
    "castigo y sin parados": "+ prohibido estacionarse",
}


def apilar(valores, cerca):
    """Altura de cada punto para que no se encimen los que valen casi igual."""
    altura = np.zeros(len(valores))
    puestos = []
    for i in np.argsort(valores):
        ocupadas = {altura[j] for j in puestos if abs(valores[j] - valores[i]) < cerca}
        while altura[i] in ocupadas:
            altura[i] += 1
        puestos.append(i)
    return altura


def dibujar_grafica():
    with open(CARPETA / "experimento.csv", encoding="utf-8") as archivo:
        filas = list(csv.DictReader(archivo))

    medidas = [
        ("completas", "Pistas nuevas completadas, de 50", (-2, 54), 1.3, "{:.0f}"),
        ("margen", "Espacio libre con la pared (0 = la toca)", (-0.04, 1.08), 0.03, "{:.2f}"),
    ]
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, (clave, titulo, limites, cerca, formato) in zip(ejes, medidas):
        for renglon, condicion in enumerate(NOMBRES):
            valores = np.array([float(f[clave]) for f in filas if f["condicion"] == condicion])
            y = renglon - 0.075 * apilar(valores, cerca)
            ax.axhline(renglon + 0.07, color=BORDE, linewidth=0.8, alpha=0.5, zorder=0)
            ax.plot(valores, y, "o", color=COCHE, markersize=9,
                    markeredgecolor=FONDO, markeredgewidth=1.2)
            promedio = valores.mean()
            ax.plot([promedio] * 2, [renglon + 0.02, renglon + 0.17], color=TEXTO, linewidth=2.5)
            ax.text(promedio, renglon + 0.2, "promedio " + formato.format(promedio),
                    ha="center", va="top", fontsize=10.5, color=TEXTO)
        ax.set_title(titulo, loc="left", fontsize=13, color=TEXTO, pad=12)
        ax.set_xlim(limites)
        ax.set_ylim(2.5, -0.75)
        ax.tick_params(length=0, labelsize=10.5)
        ax.spines[:].set_visible(False)
    ejes[0].set_yticks(range(3), NOMBRES.values(), fontsize=12, color=TEXTO)
    ejes[0].annotate("2 conductores que\naprendieron a estacionarse", (0.6, 0.86), (7, 0.62),
                     fontsize=10.5, color=TEXTO_SUAVE, va="center",
                     arrowprops={"arrowstyle": "-", "color": TEXTO_SUAVE, "linewidth": 0.8})
    fig.text(0.985, 0.02, "Cada punto es un conductor evolucionado con una semilla distinta",
             ha="right", fontsize=10, color=TEXTO_SUAVE)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=3)
    fig.savefig(CARPETA / "experimento.png", dpi=130)


if __name__ == "__main__":
    dibujar_grafica()
