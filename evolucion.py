"""Etapa 5: evolución.

Una población es una tabla de 60 filas y 14 columnas: cada fila son los
pesos de un coche. En cada generación los mejores tienen hijos.
"""

import numpy as np

from simulacion import manejar_todos

N_COCHES = 60
N_ELITE = 10
N_HIJOS = N_COCHES - N_ELITE
N_PESOS = 14
MUTACION = 0.25  # qué tan grandes son los cambios al azar de cada hijo


def elegir_elite(poblacion, aptitud):
    """Los N_ELITE coches con mayor aptitud, del mejor al peor.

    `aptitud` trae un número por coche: cuántas vueltas dio en promedio.
    """
    # TU TURNO (1 de 2)
    # Pista: np.argsort(lista) da las posiciones ordenadas de menor a mayor.
    orden = np.argsort(-aptitud)
    mejores = orden[:N_ELITE]
    return poblacion[mejores]

def crear_hijos(elite, rng):
    """N_HIJOS coches nuevos: cada uno copia a un padre y cambia un poco."""
    padres = elite[rng.integers(0, N_ELITE, N_HIJOS)]
    # TU TURNO (2 de 2)
    # Por ahora los hijos son copias exactas, sin ningún cambio.
    cambios = rng.normal(0, MUTACION, (N_HIJOS, N_PESOS))
    return padres + cambios


def calcular_aptitud(poblacion, pistas):
    """Vueltas que dio cada coche, en promedio entre todas las pistas."""
    return np.mean([manejar_todos(p, poblacion)[0] for p in pistas], axis=0)


def evolucionar(pistas, rng, generaciones=30, avisar=None, medir=calcular_aptitud):
    """Devuelve la primera población, la última y la mejor aptitud de cada
    generación. Las dos poblaciones van ordenadas del mejor coche al peor.

    `medir` decide qué significa ser "mejor": recibe la población y las pistas
    y devuelve la aptitud de cada coche.
    """
    poblacion = rng.normal(0, 1, (N_COCHES, N_PESOS))
    mejores = []
    for generacion in range(generaciones + 1):
        aptitud = medir(poblacion, pistas)
        mejores.append(aptitud.max())
        if avisar:
            avisar(generacion, aptitud)
        if generacion == 0:
            primera = poblacion[np.argsort(-aptitud)]
        if generacion < generaciones:
            elite = elegir_elite(poblacion, aptitud)
            poblacion = np.concatenate([elite, crear_hijos(elite, rng)])
    return primera, poblacion[np.argsort(-aptitud)], np.array(mejores)
