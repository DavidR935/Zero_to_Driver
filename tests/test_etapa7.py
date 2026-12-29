import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from etapa4 import pesos_a_mano
from pista import crear_centro
from prudencia import aptitud_prudente, descalificar_parados, quedo_parado
from simulacion import PistaRapida, manejar_con_margen


def test_castigo_segun_que_tanto_se_acerco():
    vueltas = np.array([2.0, 2.0, 2.0])
    margen = np.array([1.0, 0.25, 0.0])  # al centro, cerca y tocando la pared
    np.testing.assert_allclose(aptitud_prudente(vueltas, margen, 1.0), [2, 1.25, 1])
    np.testing.assert_allclose(aptitud_prudente(vueltas, margen, 2.0), [2, 0.5, 0])


def test_sin_castigo_la_aptitud_son_las_vueltas():
    vueltas = np.array([0.3, 2.4])
    np.testing.assert_allclose(aptitud_prudente(vueltas, np.array([0.1, 0.9]), 0), vueltas)


def test_el_margen_es_cero_solo_para_quien_choca():
    pista = PistaRapida(crear_centro(np.random.default_rng(0)))
    poblacion = np.array([pesos_a_mano(1.0), pesos_a_mano(-1.0)])
    _, vivo, margen, _ = manejar_con_margen(pista, poblacion)
    np.testing.assert_array_equal(vivo, [True, False])
    assert 0 < margen[0] < 1
    assert margen[1] == 0


def test_los_parados_reciben_la_peor_nota():
    aptitud = np.array([0.0, 1.9, -0.8])
    parado = np.array([True, False, False])
    np.testing.assert_allclose(descalificar_parados(aptitud, parado, 1.0), [-1, 1.9, -0.8])
    np.testing.assert_allclose(descalificar_parados(aptitud, parado, 2.0), [-2, 1.9, -0.8])


def test_quedo_parado_distingue_parados_de_chocados():
    pista = PistaRapida(crear_centro(np.random.default_rng(0)))
    # Pesos en cero: nunca acelera. Los otros manejan bien y chocan.
    poblacion = np.array([np.zeros(14), pesos_a_mano(1.0), pesos_a_mano(-1.0)])
    _, vivo, _, caminos = manejar_con_margen(pista, poblacion, guardar_caminos=True)
    np.testing.assert_array_equal(quedo_parado(vivo, caminos), [True, False, False])
