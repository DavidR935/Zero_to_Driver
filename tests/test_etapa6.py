import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from etapa4 import pesos_a_mano
from prueba import contar_completas, crear_pistas_nuevas, evaluar
from simulacion import manejar_todos


def test_evaluar_da_un_numero_por_pista_y_en_orden():
    pistas = crear_pistas_nuevas()[:4]
    conductor = pesos_a_mano(0.5)
    vueltas = evaluar(conductor, pistas)
    assert vueltas.shape == (4,)
    esperadas = [manejar_todos(p, conductor[None])[0][0] for p in pistas]
    np.testing.assert_allclose(vueltas, esperadas)


def test_contar_completas_incluye_la_vuelta_exacta():
    assert contar_completas(np.array([0.2, 1.0, 2.3, 0.99, -1.5])) == 2
    assert contar_completas(np.array([0.1, 0.5])) == 0
