"""Versión rápida de `manejar`, para muchos coches a la vez.

Hace lo mismo que coche.py, sensores.py y cerebro.py, pero con arreglos: en
vez de una x hay una x por coche. Para que los sensores sean rápidos, cada
pista guarda un mapa cuadriculado que dice qué celdas están libres.
"""

import numpy as np

from cerebro import ACELERACION_MAX, GIRO_MAX, VELOCIDAD_MAX
from pista import MEDIO_ANCHO
from sensores import ANGULOS, MAX_PASOS, PASO_RAYO

CELDA = 0.05
LIMITE = 16.0
RECORRIDO = PASO_RAYO * np.arange(1, MAX_PASOS + 1)


class PistaRapida:
    def __init__(self, centro):
        self.centro = centro
        n = round(2 * LIMITE / CELDA)
        eje = -LIMITE + CELDA * (np.arange(n) + 0.5)
        libre = np.zeros((n, n), dtype=bool)
        yy = eje[None, :]
        # Una celda está libre si algún punto del centro queda cerca.
        for x, y in centro:
            i = np.abs(eje - x) <= MEDIO_ANCHO
            j = np.abs(eje - y) <= MEDIO_ANCHO
            cerca = (eje[i, None] - x) ** 2 + (yy[:, j] - y) ** 2 <= MEDIO_ANCHO**2
            libre[np.ix_(i, j)] |= cerca
        self.libre = libre.ravel()
        self.n = n

    def medir(self, x, y, angulo):
        """Las 5 distancias de cada coche: arreglo de forma (coches, 5)."""
        direccion = angulo[:, None] + ANGULOS
        px = x[:, None, None] + np.cos(direccion)[..., None] * RECORRIDO
        py = y[:, None, None] + np.sin(direccion)[..., None] * RECORRIDO
        i = ((px + LIMITE) / CELDA).astype(int).clip(0, self.n - 1)
        j = ((py + LIMITE) / CELDA).astype(int).clip(0, self.n - 1)
        pared = ~self.libre[i * self.n + j]
        pasos = np.where(pared.any(axis=2), pared.argmax(axis=2), MAX_PASOS)
        return pasos / MAX_PASOS  # ya entre 0 y 1


def manejar_todos(pista, poblacion, pasos=500, guardar_caminos=False):
    """Pone a manejar a todos los coches en una pista.

    Devuelve cuántas vueltas dio cada uno (con decimales), cuáles siguen
    vivos y, si se piden, sus caminos con forma (pasos + 1, coches, 2).
    """
    vueltas, vivo, _, caminos = manejar_con_margen(
        pista, poblacion, pasos, guardar_caminos
    )
    return vueltas, vivo, caminos


def manejar_con_margen(pista, poblacion, pasos=500, guardar_caminos=False):
    """Igual que manejar_todos, pero también devuelve el margen de cada coche.

    El margen es el espacio que le quedó en su momento más apretado: 1 es ir
    siempre al centro de la pista y 0 es tocar la pared.
    """
    centro = pista.centro
    n_puntos, n = len(centro), len(poblacion)
    pesos = poblacion.reshape(n, 2, 7)

    x = np.full(n, centro[0, 0])
    y = np.full(n, centro[0, 1])
    dx, dy = centro[1] - centro[0]
    angulo = np.full(n, np.arctan2(dy, dx))
    velocidad = np.zeros(n)
    punto = np.zeros(n, dtype=int)
    avance = np.zeros(n)
    vivo = np.ones(n, dtype=bool)
    mas_lejos = np.zeros(n)  # lo más que se alejó del centro de la pista
    caminos = [np.column_stack([x, y])]

    for _ in range(pasos):
        v = np.flatnonzero(vivo)
        if len(v) == 0:
            break
        entradas = np.column_stack([
            pista.medir(x[v], y[v], angulo[v]),
            velocidad[v] / VELOCIDAD_MAX,
            np.ones(len(v)),
        ])
        decision = np.tanh(np.einsum("cde,ce->cd", pesos[v], entradas))
        angulo[v] += GIRO_MAX * decision[:, 0]
        velocidad[v] = np.clip(
            velocidad[v] + ACELERACION_MAX * decision[:, 1], 0, VELOCIDAD_MAX
        )
        x[v] += velocidad[v] * np.cos(angulo[v])
        y[v] += velocidad[v] * np.sin(angulo[v])

        distancia2 = (centro[:, 0] - x[v, None]) ** 2 + (centro[:, 1] - y[v, None]) ** 2
        cercano = distancia2.argmin(axis=1)
        # Cuántos puntos avanzó; hacia atrás resta, y pasar de 299 a 0 suma 1.
        salto = (cercano - punto[v] + n_puntos // 2) % n_puntos - n_puntos // 2
        avance[v] += salto
        punto[v] = cercano
        distancia = np.sqrt(distancia2.min(axis=1))
        mas_lejos[v] = np.maximum(mas_lejos[v], distancia)
        vivo[v] = distancia <= MEDIO_ANCHO
        if guardar_caminos:
            caminos.append(np.column_stack([x, y]))

    margen = np.clip(1 - mas_lejos / MEDIO_ANCHO, 0, 1)
    return avance / n_puntos, vivo, margen, np.array(caminos)
