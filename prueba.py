"""Etapa 6: probar un conductor en pistas que nunca ha visto."""

import numpy as np

from pista import crear_centro
from simulacion import PistaRapida, manejar_todos

N_PRUEBA = 50


def crear_pistas_nuevas():
    """50 pistas fijas, distintas de las del entrenamiento.

    Siempre son las mismas, para poder comparar conductores entre sí.
    """
    return [
        PistaRapida(crear_centro(np.random.default_rng(1000 + i)))
        for i in range(N_PRUEBA)
    ]


def evaluar(conductor, pistas):
    """Cuántas vueltas dio el conductor en cada pista: un número por pista."""
    # manejar_todos espera una tabla de coches; esta tiene uno solo.
    poblacion = conductor.reshape(1, 14)
    resultados = []
    # TU TURNO (1 de 2)
    # Pista: es la misma forma que medir_sensores: un for y un append.
    for pista in pistas:
        vueltas, vivo, caminos = manejar_todos(pista, poblacion)
        resultados.append(vueltas[0])
    return np.array(resultados)


def contar_completas(vueltas):
    """En cuántas pistas dio al menos una vuelta."""
    # TU TURNO (2 de 2)
    # Pista: vueltas >= 1 da True o False por pista, y True cuenta como 1.
    return np.sum(vueltas >= 1)
