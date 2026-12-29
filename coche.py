"""Etapa 2: un coche que avanza, gira y choca.

El coche es solo cuatro números: x, y, ángulo y velocidad. La simulación
repite muchos pasitos; en cada uno cambia un poco esos números.
"""

import numpy as np

from pista import MEDIO_ANCHO

VELOCIDAD = 0.2  # distancia que recorre en cada paso


def avanzar(x, y, angulo, velocidad):
    """Nueva posición después de un paso, en la dirección de `angulo`.

    Devuelve dos valores: la x nueva y la y nueva.
    """
    # TU TURNO (1 de 2)
    # Pista: es la misma idea que polar_a_xy, pero no partes del centro del
    # mapa: partes de donde ya está el coche.
    x_carro = x + velocidad * np.cos(angulo)
    y_carro = y + velocidad * np.sin(angulo)
    return x_carro, y_carro
    


def choco(x, y, centro):
    """True si el coche ya se salió de la pista; False si sigue dentro."""
    # TU TURNO (2 de 2)
    # Por ahora nunca choca: atraviesa las paredes.
    dx = centro[:, 0] - x
    dy = centro[:, 1] - y
    distancias = np.sqrt(dx ** 2 + dy ** 2)
    mas_cercana = distancias.min()
    return mas_cercana > MEDIO_ANCHO

def simular(centro, giro, pasos=400):
    """Maneja con el volante fijo: gira `giro` radianes en cada paso.

    Devuelve los puntos por donde pasó y si terminó chocando.
    """
    x, y = centro[0]
    # Arranca mirando hacia el siguiente punto de la pista.
    dx, dy = centro[1] - centro[0]
    angulo = np.arctan2(dy, dx)

    camino = [(x, y)]
    for _ in range(pasos):
        angulo = angulo + giro
        x, y = avanzar(x, y, angulo, VELOCIDAD)
        camino.append((x, y))
        if choco(x, y, centro):
            return np.array(camino), True
    return np.array(camino), False
