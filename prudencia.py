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

def quedo_parado(vivo, caminos):
    """True para cada coche que no chocó, pero terminó sin moverse."""
    return vivo & np.all(caminos[-1] == caminos[-2], axis=1)


def descalificar_parados(aptitud, parado, castigo):
    """Pone la peor nota, -castigo, a los coches parados.

    Los demás conservan su aptitud. `parado` trae True o False por coche.
    """
    # TU TURNO
    # Pista: np.where(condicion, a, b) usa a donde es True y b donde es False.
    return np.where(parado, -castigo, aptitud)


def crear_medida(castigo, prohibir_parados=False):
    """La función que usa `evolucionar` para calificar a los coches."""

    def medir(poblacion, pistas):
        notas = []
        for pista in pistas:
            vueltas, vivo, margen, caminos = manejar_con_margen(
                pista, poblacion, guardar_caminos=prohibir_parados
            )
            aptitud = aptitud_prudente(vueltas, margen, castigo)
            if prohibir_parados:
                parado = quedo_parado(vivo, caminos)
                aptitud = descalificar_parados(aptitud, parado, castigo)
            notas.append(aptitud)
        return np.mean(notas, axis=0)

    return medir
