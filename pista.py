"""Etapa 1: crear pistas aleatorias.

Una pista es una línea central cerrada más un ancho.
"""

import numpy as np

RADIO_MEDIO = 10.0
MEDIO_ANCHO = 1.0


def radio_pista(rng, theta):
    """Distancia del centro del mapa a la pista, para cada ángulo de `theta`.

    Empieza en RADIO_MEDIO y le suma tres ondas, con k = 2, 3 y 4:

        amplitud * cos(k * theta + fase)

    La amplitud es un número al azar entre 0.3 y 1.3, y la fase, entre 0 y 2π.
    Cada onda lleva su propia amplitud y su propia fase.

    Devuelve un arreglo del mismo tamaño que `theta`.
    """
    r = np.full(len(theta), RADIO_MEDIO)
    for k in (2, 3, 4):
        amplitud = rng.uniform(0.3, 1.3)
        fase = rng.uniform(0, 2 * np.pi)
        r = r + amplitud * np.cos(k * theta + fase)
    return r 

def polar_a_xy(theta, r):
    """Convierte ángulo y distancia en puntos (x, y).

    Devuelve un arreglo de forma (n, 2): una fila por punto.
    """
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return np.column_stack([x, y])


def crear_centro(rng, n=300):
    """Línea central de una pista aleatoria, con n puntos."""
    # endpoint=False evita repetir el primer punto: 0 y 2π son el mismo lugar.
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return polar_a_xy(theta, radio_pista(rng, theta))


def bordes(centro, medio_ancho=MEDIO_ANCHO):
    """Borde interior y exterior, a `medio_ancho` de la línea central."""
    # La dirección de la pista en cada punto: del punto anterior al siguiente.
    tangente = np.roll(centro, -1, axis=0) - np.roll(centro, 1, axis=0)
    tangente /= np.linalg.norm(tangente, axis=1, keepdims=True)
    # Girar (x, y) 90 grados da (y, -x): apunta hacia afuera de la pista.
    normal = np.column_stack([tangente[:, 1], -tangente[:, 0]])
    return centro - medio_ancho * normal, centro + medio_ancho * normal
