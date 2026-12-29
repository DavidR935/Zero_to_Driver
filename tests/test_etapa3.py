import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from sensores import ALCANCE, ANGULOS, PASO_RAYO, medir_rayo, medir_sensores

# Una calle recta y larga: las paredes están en y = 1 y y = -1.
X = np.arange(-30, 30, 0.05)
RECTA = np.column_stack([X, np.zeros_like(X)])
# El rayo avanza a pasitos, así que mide con un error de hasta un pasito.
ERROR = PASO_RAYO + 0.01


def test_rayo_mide_hasta_la_pared():
    assert abs(medir_rayo(0, 0, np.pi / 2, RECTA) - 1.0) <= ERROR
    assert abs(medir_rayo(0, -0.7, np.pi / 2, RECTA) - 1.7) <= ERROR
    # A 30 grados el camino a la pared es más largo: 1 / sen(30°) = 2.
    assert abs(medir_rayo(0, 0, np.pi / 6, RECTA) - 2.0) <= ERROR


def test_rayo_sin_pared_devuelve_el_alcance():
    assert np.isclose(medir_rayo(0, 0, 0, RECTA), ALCANCE)


def test_sensores_en_orden_y_girando_con_el_coche():
    # Más cerca de la pared izquierda: 0.5 a la izquierda, 1.5 a la derecha.
    for angulo in (0, np.pi):
        y = 0.5 if angulo == 0 else -0.5
        medidas = medir_sensores(0, y, angulo, RECTA)
        assert len(medidas) == 5
        libre = np.where(ANGULOS > 0, 0.5, 1.5)
        with np.errstate(divide="ignore"):
            esperadas = np.minimum(libre / np.abs(np.sin(ANGULOS)), ALCANCE)
        np.testing.assert_allclose(medidas, esperadas, atol=ERROR)
