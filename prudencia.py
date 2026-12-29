"""Etapa 7: una aptitud que también castiga pasar cerca de la pared."""

import numpy as np

from simulacion import manejar_con_margen

CASTIGO = 1.0  # cuántas vueltas pierde un coche que llega a tocar la pared


def aptitud_prudente(vueltas, margen, castigo):
    """Vueltas de cada coche, menos un castigo por acercarse a la pared.

    `margen` va de 0 (tocó la pared) a 1 (siempre al centro). Quien siempre
    fue al centro no pierde nada; quien tocó la pared pierde `castigo` completo.
    """
    # TU TURNO (1 de 1)
    # Pista: si margen es el espacio que le quedó, ¿cuánto se acercó?
    cercania = 1 - margen
    return vueltas - castigo * cercania

def crear_medida(castigo):
    """La función que usa `evolucionar` para calificar a los coches."""

    def medir(poblacion, pistas):
        notas = []
        for pista in pistas:
            vueltas, _, margen, _ = manejar_con_margen(pista, poblacion)
            notas.append(aptitud_prudente(vueltas, margen, castigo))
        return np.mean(notas, axis=0)

    return medir
