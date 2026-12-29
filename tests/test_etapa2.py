import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from coche import avanzar, choco, simular

# Una pista circular de radio 10, para saber las respuestas de antemano.
THETA = np.linspace(0, 2 * np.pi, 300, endpoint=False)
CIRCULO = 10 * np.column_stack([np.cos(THETA), np.sin(THETA)])


def test_avanzar_parte_de_donde_esta_el_coche():
    np.testing.assert_allclose(avanzar(5, 3, 0, 2), (7, 3), atol=1e-12)
    np.testing.assert_allclose(avanzar(5, 3, np.pi / 2, 2), (5, 5), atol=1e-12)
    np.testing.assert_allclose(avanzar(5, 3, np.pi, 2), (3, 3), atol=1e-12)


def test_choco_solo_fuera_de_la_pista():
    assert not choco(10, 0, CIRCULO), "en el centro de la pista"
    assert not choco(0, 10.8, CIRCULO), "cerca del borde, pero dentro"
    assert not choco(-9.2, 0, CIRCULO), "cerca del borde interior, pero dentro"
    assert choco(11.5, 0, CIRCULO), "pasó el borde exterior"
    assert choco(0, 8.5, CIRCULO), "pasó el borde interior"


def test_choca_derecho_y_da_la_vuelta_con_el_giro_justo():
    _, choque = simular(CIRCULO, giro=0.0)
    assert choque
    # Avanza 0.2 por paso en un círculo de radio 10: 0.2 / 10 = 0.02 por paso.
    _, choque = simular(CIRCULO, giro=0.02)
    assert not choque
