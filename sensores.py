"""Etapa 3: los ojos del coche.

Un sensor es un rayo que sale del coche y avanza hasta topar con la pared.
La distancia que alcanzó a recorrer es lo que "ve" el coche en esa dirección.
"""

import numpy as np

from coche import avanzar, choco

# Hacia dónde mira cada sensor, comparado con el frente del coche.
# Negativo es a su derecha, 0 es al frente y positivo es a su izquierda.
ANGULOS = np.radians([-60, -30, 0, 30, 60])

PASO_RAYO = 0.2  # cuánto avanza el rayo en cada pasito
MAX_PASOS = 30  # pasitos que da como máximo
ALCANCE = PASO_RAYO * MAX_PASOS  # lo más lejos que puede ver: 6


def medir_rayo(x, y, direccion, centro):
    """Distancia libre desde (x, y) hacia `direccion`, hasta la pared.

    Si no encuentra pared en MAX_PASOS pasitos, devuelve ALCANCE.
    """
    for i in range(MAX_PASOS):
        # TU TURNO (1 de 2)
        # Pista: el rayo se mueve igual que el coche. Ya tienes una función
        # que avanza y otra que dice si algo se salió de la pista.
        # Pista: cuando i vale 3, el rayo ya había dado 3 pasitos libres.
        x, y = avanzar(x, y, direccion, PASO_RAYO)
        if choco(x, y, centro):
            return i * PASO_RAYO
    return ALCANCE


def medir_sensores(x, y, angulo, centro):
    """Las 5 distancias, en el mismo orden que ANGULOS."""
    # TU TURNO (2 de 2)
    # Por ahora solo funciona el sensor del frente; los otros 4 dan cero.
    distancias = []
    for a in ANGULOS:
        distancia = medir_rayo(x,y, angulo + a, centro)
        distancias.append(distancia)
    return np.array(distancias)
