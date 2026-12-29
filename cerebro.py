"""Etapa 4: el cerebro del coche, hecho de 14 números.

En cada paso el coche tiene 7 entradas: sus 5 sensores, su velocidad y un 1
fijo. El cerebro las combina con 14 pesos y saca 2 decisiones: volante y
acelerador.
"""

import numpy as np

from coche import avanzar, choco
from sensores import ALCANCE, medir_sensores

GIRO_MAX = 0.15  # lo más que puede girar en un paso, en radianes
ACELERACION_MAX = 0.02  # lo más que puede cambiar su velocidad en un paso
VELOCIDAD_MAX = 0.3


def crear_entradas(distancias, velocidad):
    """Los 7 números que recibe el cerebro.

    Se dividen entre su máximo para que todos queden entre 0 y 1; así ninguno
    pesa más que otro solo por usar números más grandes.
    """
    return np.array([*(distancias / ALCANCE), velocidad / VELOCIDAD_MAX, 1.0])


def pensar(pesos, entradas):
    """Convierte 7 entradas en 2 decisiones, cada una entre -1 y 1.

    Los primeros 7 pesos son del volante y los otros 7, del acelerador.
    Devuelve dos valores: volante y acelerador.
    """
    pesos_volante = pesos[:7]
    pesos_acelerador = pesos[7:]
    # TU TURNO (1 de 2)
    # Pista: multiplica cada entrada por su peso y suma todo.
    # Pista: np.tanh(numero) lo deja entre -1 y 1.
    volante = np.tanh(np.dot(pesos_volante, entradas))
    acelerador = np.tanh(np.dot(pesos_acelerador, entradas))
    return volante, acelerador


def aplicar(angulo, velocidad, volante, acelerador):
    """Aplica las decisiones. Devuelve el ángulo y la velocidad nuevos."""
    # TU TURNO (2 de 2)
    # Por ahora ignora al cerebro: va derecho y a velocidad fija.
    angulo = angulo + GIRO_MAX * volante
    velocidad = velocidad + ACELERACION_MAX * acelerador
    velocidad = np.clip(velocidad, 0, VELOCIDAD_MAX)
    return angulo, velocidad


def manejar(centro, pesos, pasos=500):
    """Deja que el cerebro maneje. Devuelve su camino y si chocó."""
    x, y = centro[0]
    dx, dy = centro[1] - centro[0]
    angulo = np.arctan2(dy, dx)
    velocidad = 0.0

    camino = [(x, y)]
    for _ in range(pasos):
        distancias = medir_sensores(x, y, angulo, centro)
        entradas = crear_entradas(distancias, velocidad)
        volante, acelerador = pensar(pesos, entradas)
        angulo, velocidad = aplicar(angulo, velocidad, volante, acelerador)
        x, y = avanzar(x, y, angulo, velocidad)
        camino.append((x, y))
        if choco(x, y, centro):
            return np.array(camino), True
    return np.array(camino), False
