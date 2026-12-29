"""¿Castigar la cercanía a la pared da conductores más confiables?

Compara tres formas de calificar: solo vueltas, con castigo por acercarse a la
pared, y con castigo más la regla de no quedarse parado. Cada semilla usa las
mismas pistas y la misma población inicial en las tres, y cada conductor se
prueba en las 50 pistas nuevas. Lo repite con 10 semillas.

Uso: python experimento.py
"""

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from evolucion import evolucionar
from grafica import dibujar_grafica
from pista import crear_centro
from prudencia import CASTIGO, crear_medida
from prueba import contar_completas, crear_pistas_nuevas
from simulacion import PistaRapida, manejar_con_margen

SEMILLAS = range(10)
CONDICIONES = {
    "sin castigo": crear_medida(0.0),
    "con castigo": crear_medida(CASTIGO),
    "castigo y sin parados": crear_medida(CASTIGO, prohibir_parados=True),
}
CARPETA = Path(__file__).parent / "resultados"


def probar(semilla, condicion):
    """Evoluciona un conductor y lo mide en las 50 pistas nuevas."""
    rng = np.random.default_rng(semilla)
    pistas = [PistaRapida(crear_centro(rng)) for _ in range(4)]
    _, ultima, _ = evolucionar(pistas, rng, medir=CONDICIONES[condicion])

    vueltas, margenes = [], []
    for pista in crear_pistas_nuevas():
        v, _, m, _ = manejar_con_margen(pista, ultima[:1])
        vueltas.append(v[0])
        margenes.append(m[0])
    vueltas = np.array(vueltas)
    completo = vueltas >= 1
    return {
        "semilla": semilla,
        "condicion": condicion,
        "completas": int(contar_completas(vueltas)),
        # La velocidad se compara solo donde sí completó la vuelta. Si no
        # completó ninguna, no hay dato (nan) y no entra en el promedio.
        "vueltas": round(float(vueltas[completo].mean()), 3) if completo.any() else np.nan,
        "margen": round(float(np.median(margenes)), 3),
    }


if __name__ == "__main__":
    casos = [(s, c) for s in SEMILLAS for c in CONDICIONES]
    print(f"Evolucionando {len(casos)} conductores, tarda un poco...", flush=True)
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as grupo:
        filas = []
        for fila in grupo.map(probar, *zip(*casos)):
            filas.append(fila)
            print(
                f"semilla {fila['semilla']}, {fila['condicion']:21s}: "
                f"{fila['completas']:2d} de 50, {fila['vueltas']:.2f} vueltas, "
                f"margen {fila['margen']:.2f}",
                flush=True,
            )

    CARPETA.mkdir(exist_ok=True)
    with open(CARPETA / "experimento.csv", "w", newline="", encoding="utf-8") as archivo:
        tabla = csv.DictWriter(archivo, fieldnames=filas[0])
        tabla.writeheader()
        tabla.writerows(filas)

    for nombre in CONDICIONES:
        grupo = [f for f in filas if f["condicion"] == nombre]
        promedio = {k: np.nanmean([f[k] for f in grupo]) for k in ("completas", "vueltas", "margen")}
        print(
            f"PROMEDIO {nombre}: {promedio['completas']:.1f} de 50, "
            f"{promedio['vueltas']:.2f} vueltas, margen {promedio['margen']:.2f}"
        )
    dibujar_grafica()
    plt.show()
