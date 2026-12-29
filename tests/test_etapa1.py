import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from pista import RADIO_MEDIO, crear_centro, polar_a_xy, radio_pista

THETA = np.linspace(0, 2 * np.pi, 300, endpoint=False)


def test_polar_a_xy_en_puntos_conocidos():
    puntos = polar_a_xy(np.array([0, np.pi / 2, np.pi]), np.array([1.0, 2.0, 3.0]))
    assert puntos.shape == (3, 2)
    np.testing.assert_allclose(puntos, [[1, 0], [0, 2], [-3, 0]], atol=1e-12)


def test_radio_son_tres_ondas_sobre_el_radio_medio():
    for semilla in range(20):
        r = radio_pista(np.random.default_rng(semilla), THETA)
        assert r.shape == THETA.shape
        # La transformada de Fourier dice cuánto hay de cada onda k.
        ondas = np.abs(np.fft.rfft(r)) / len(r)
        assert np.isclose(ondas[0], RADIO_MEDIO), "el radio medio debe ser 10"
        amplitudes = 2 * ondas[1:]
        assert np.all((amplitudes[1:4] >= 0.3) & (amplitudes[1:4] <= 1.3)), "ondas 2, 3 y 4"
        assert np.isclose(amplitudes[0], 0) and np.allclose(amplitudes[4:], 0), "sobran ondas"
        assert len(set(np.round(amplitudes[1:4], 6))) == 3, "cada onda lleva su amplitud"


def test_la_semilla_decide_la_pista():
    a, b, c = (crear_centro(np.random.default_rng(s)) for s in (7, 7, 8))
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)
