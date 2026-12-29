import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from cerebro import (ACELERACION_MAX, GIRO_MAX, VELOCIDAD_MAX, aplicar,
                     manejar, pensar)
from etapa4 import pesos_a_mano
from pista import crear_centro

ENTRADAS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0])


def test_pensar_con_pesos_en_cero_no_hace_nada():
    np.testing.assert_allclose(pensar(np.zeros(14), ENTRADAS), (0, 0))


def test_pensar_usa_cada_peso_con_su_entrada():
    for i in range(7):
        pesos = np.zeros(14)
        pesos[i] = 1  # solo un peso del volante
        np.testing.assert_allclose(pensar(pesos, ENTRADAS), (np.tanh(ENTRADAS[i]), 0))
        pesos = np.zeros(14)
        pesos[7 + i] = -1  # solo un peso del acelerador
        np.testing.assert_allclose(pensar(pesos, ENTRADAS), (0, -np.tanh(ENTRADAS[i])))


def test_pensar_suma_y_se_queda_entre_menos_1_y_1():
    volante, acelerador = pensar(np.full(14, 0.1), ENTRADAS)
    np.testing.assert_allclose(volante, np.tanh(0.31))
    volante, acelerador = pensar(np.full(14, 100.0), ENTRADAS)
    assert volante <= 1 and acelerador <= 1


def test_aplicar_gira_y_acelera():
    angulo, velocidad = aplicar(1.0, 0.1, 0.5, -1.0)
    np.testing.assert_allclose(angulo, 1.0 + 0.5 * GIRO_MAX)
    np.testing.assert_allclose(velocidad, 0.1 - ACELERACION_MAX)


def test_aplicar_respeta_los_limites_de_velocidad():
    assert aplicar(0, VELOCIDAD_MAX, 0, 1)[1] == VELOCIDAD_MAX
    assert aplicar(0, 0, 0, -1)[1] == 0, "no debe ir en reversa"


def test_la_regla_a_mano_maneja_sin_chocar():
    for semilla in range(3):
        centro = crear_centro(np.random.default_rng(semilla))
        camino, choque = manejar(centro, pesos_a_mano(1.0))
        assert not choque
        assert len(camino) == 501
