import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from cerebro import manejar
from etapa4 import pesos_a_mano
from evolucion import (MUTACION, N_COCHES, N_ELITE, N_HIJOS, N_PESOS,
                       crear_hijos, elegir_elite, evolucionar)
from pista import crear_centro
from simulacion import PistaRapida, manejar_todos


def test_la_version_rapida_maneja_igual_que_la_tuya():
    centro = crear_centro(np.random.default_rng(0))
    fuerzas = [1.0, 0.5, 0.25, -1.0]
    poblacion = np.array([pesos_a_mano(f) for f in fuerzas])
    _, vivo, _ = manejar_todos(PistaRapida(centro), poblacion)
    choques = [manejar(centro, pesos)[1] for pesos in poblacion]
    np.testing.assert_array_equal(vivo, ~np.array(choques))


def test_elite_son_los_10_mejores_en_orden():
    rng = np.random.default_rng(0)
    aptitud = rng.permutation(N_COCHES).astype(float)
    # Cada coche lleva su aptitud escrita en los pesos, para reconocerlo.
    poblacion = np.repeat(aptitud[:, None], N_PESOS, axis=1)
    elite = elegir_elite(poblacion, aptitud)
    assert elite.shape == (N_ELITE, N_PESOS)
    np.testing.assert_array_equal(elite[:, 0], np.arange(59, 49, -1))


def test_hijos_se_parecen_a_un_padre_pero_cambian():
    # Padres muy distintos entre sí: 0, 100, 200...
    elite = np.repeat(100.0 * np.arange(N_ELITE)[:, None], N_PESOS, axis=1)
    hijos = crear_hijos(elite, np.random.default_rng(0))
    assert hijos.shape == (N_HIJOS, N_PESOS)
    cambios = hijos - 100 * np.round(hijos / 100)
    assert np.all(cambios != 0), "cada peso debe cambiar un poco"
    assert len(np.unique(cambios)) == cambios.size, "cada peso cambia distinto"
    assert abs(cambios.mean()) < 0.05
    assert abs(cambios.std() - MUTACION) < 0.05


def test_la_evolucion_mejora_y_nunca_retrocede():
    rng = np.random.default_rng(4)
    pistas = [PistaRapida(crear_centro(rng))]
    _, _, mejores = evolucionar(pistas, rng, generaciones=4)
    assert np.all(np.diff(mejores) >= 0), "la élite pasa intacta"
    assert mejores[-1] > mejores[0]
