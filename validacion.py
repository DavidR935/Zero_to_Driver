"""Comprobación final en 200 pistas que no se usaron para nada más.

Las 50 pistas de la etapa 6 sirvieron para encontrar y corregir la trampa de
los coches estacionados, así que ya no son un examen limpio. Estas sí.

Uso: python validacion.py
"""

import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from evolucion import evolucionar
from experimento import CARPETA, CONDICIONES, SEMILLAS
from pista import crear_centro
from prueba import contar_completas, evaluar
from simulacion import PistaRapida

N_PISTAS = 200


def probar(semilla, condicion):
    rng = np.random.default_rng(semilla)
    pistas = [PistaRapida(crear_centro(rng)) for _ in range(4)]
    _, ultima, _ = evolucionar(pistas, rng, medir=CONDICIONES[condicion])
    nuevas = [
        PistaRapida(crear_centro(np.random.default_rng(5000 + i))) for i in range(N_PISTAS)
    ]
    return semilla, condicion, int(contar_completas(evaluar(ultima[0], nuevas)))


if __name__ == "__main__":
    casos = [(s, c) for c in CONDICIONES for s in SEMILLAS]
    print(f"Evolucionando {len(casos)} conductores, tarda un poco...", flush=True)
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as grupo:
        filas = list(grupo.map(probar, *zip(*casos)))

    CARPETA.mkdir(exist_ok=True)
    with open(CARPETA / "validacion.csv", "w", newline="", encoding="utf-8") as archivo:
        tabla = csv.writer(archivo)
        tabla.writerow(["semilla", "condicion", "completas"])
        tabla.writerows(filas)
    for condicion in CONDICIONES:
        total = sum(n for _, c, n in filas if c == condicion)
        print(f"{condicion}: {total} de {N_PISTAS * len(SEMILLAS)}")
