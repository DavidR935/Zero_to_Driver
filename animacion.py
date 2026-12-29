"""Las tres animaciones del README. No cambian nada del entrenamiento.

    evolucion.gif    los 60 coches en varias generaciones
    experimento.gif  el mejor conductor de cada forma de calificar
    pistas.gif       el conductor final en 8 pistas que nunca vio

Uso: python animacion.py [evolucion] [experimento] [pistas]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from estilo import CHOQUE, COCHE, TEXTO, TEXTO_SUAVE, Carrera, guardar_gif
from evolucion import evolucionar
from pista import crear_centro
from prudencia import CASTIGO, crear_medida
from prueba import crear_pistas_nuevas
from simulacion import PistaRapida

SEMILLA = 4  # empieza muy mal, así que el aprendizaje se nota
CARPETA = Path(__file__).parent / "resultados"
MEDIDA_FINAL = crear_medida(CASTIGO, prohibir_parados=True)


def poblacion_en(generacion, medida=MEDIDA_FINAL):
    """La población de esa generación, del mejor coche al peor.

    Con la misma semilla, evolucionar menos generaciones pasa por los mismos
    coches: es detener la película antes.
    """
    rng = np.random.default_rng(SEMILLA)
    pistas = [PistaRapida(crear_centro(rng)) for _ in range(4)]
    return evolucionar(pistas, rng, generaciones=generacion, medir=medida)[1]


def titular(ax, titulo, x=0.5):
    """Título y una línea debajo que puede cambiar en cada cuadro."""
    ax.text(x, 1.13, titulo, transform=ax.transAxes, ha="center", fontsize=15, color=TEXTO)
    return ax.text(x, 1.04, "", transform=ax.transAxes, ha="center", fontsize=11,
                   color=TEXTO_SUAVE)


def animar_evolucion(pistas_nuevas):
    generaciones = (0, 1, 3, 30)
    pasos = 300
    fig, ejes = plt.subplots(1, 4, figsize=(12, 3.7))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.8, wspace=0.04)
    carreras, notas = [], []
    for ax, generacion in zip(ejes, generaciones):
        carreras.append(Carrera(ax, pistas_nuevas[0], poblacion_en(generacion), pasos,
                                tamano=4.5))
        notas.append(titular(ax, f"Generación {generacion}"))

    def dibujar(paso):
        for carrera, nota in zip(carreras, notas):
            carrera.mostrar(paso)
            n = len(carrera.vivo)
            if paso == pasos:
                nota.set_text(f"{np.sum(carrera.vueltas >= 1)} de {n} dieron la vuelta")
                nota.set_color(TEXTO)
            else:
                nota.set_text(f"{carrera.chocados(paso).sum()} de {n} chocaron")
                nota.set_color(TEXTO_SUAVE)

    guardar_gif(fig, dibujar, pasos, CARPETA / "evolucion.gif")


def animar_experimento(pistas_nuevas):
    casos = [
        ("Solo llegar lejos", crear_medida(0.0)),
        ("+ castigo por acercarse", crear_medida(CASTIGO)),
        ("+ prohibido estacionarse", MEDIDA_FINAL),
    ]
    pasos = 300
    fig, ejes = plt.subplots(1, 3, figsize=(12, 4.7))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.82, wspace=0.04)
    carreras, notas = [], []
    for ax, (titulo, medida) in zip(ejes, casos):
        mejor = poblacion_en(30, medida)[:1]
        # Una de las 2 pistas, de 50, donde falla el conductor sin castigo.
        carreras.append(Carrera(ax, pistas_nuevas[34], mejor, pasos, faros=True, tamano=8))
        notas.append(titular(ax, titulo))

    def dibujar(paso):
        for carrera, nota in zip(carreras, notas):
            carrera.mostrar(paso)
            parado = np.all(carrera.caminos[-1] == carrera.caminos[0])
            if carrera.chocados(paso)[0]:
                nota.set_text("chocó")
                nota.set_color(CHOQUE)
            elif parado:
                nota.set_text("no se mueve: así nunca lo castigan")
                nota.set_color(TEXTO_SUAVE)
            elif paso == pasos and carrera.vueltas[0] >= 1:
                nota.set_text("dio la vuelta completa")
                nota.set_color(COCHE)
            else:
                nota.set_text("manejando")
                nota.set_color(TEXTO_SUAVE)

    guardar_gif(fig, dibujar, pasos, CARPETA / "experimento.gif")


def animar_pistas(pistas_nuevas):
    pasos = 300
    conductor = poblacion_en(30)[:1]
    fig, ejes = plt.subplots(2, 4, figsize=(12, 6.2))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99, wspace=0.03, hspace=0.03)
    carreras = [
        Carrera(ax, pista, conductor, pasos, faros=True, tamano=7)
        for ax, pista in zip(ejes.flat, pistas_nuevas)
    ]

    def dibujar(paso):
        for carrera in carreras:
            carrera.mostrar(paso)

    guardar_gif(fig, dibujar, pasos, CARPETA / "pistas.gif", pausa=0)


if __name__ == "__main__":
    escenas = {
        "evolucion": animar_evolucion,
        "experimento": animar_experimento,
        "pistas": animar_pistas,
    }
    pedidas = sys.argv[1:] or list(escenas)
    nuevas = crear_pistas_nuevas()
    for nombre in pedidas:
        escenas[nombre](nuevas)
