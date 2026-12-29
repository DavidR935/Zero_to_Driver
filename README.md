# Zero to Driver

Un coche que aprende a manejar con **14 números**. Nadie le enseña: 60 coches salen al azar, los 10 mejores tienen hijos con pequeños cambios y, en 30 generaciones, manejan en pistas que nunca vieron.

Hecho desde cero con NumPy, sin gradientes ni librerías de IA.

![Los 60 coches en las generaciones 0, 1, 3 y 30](resultados/evolucion.gif)

## La evolución me hizo trampa

El primer conductor llegaba lejos, pero rozando las paredes, y a veces chocaba. Tenía sentido: yo solo premiaba la distancia. Así que lo castigué por acercarse a la pared.

En 2 de 10 intentos, la evolución encontró una salida que no esperaba: **estacionarse**. Si no te mueves, nunca te acercas a nada. Agregué una regla más, que quedarse quieto recibe la peor calificación, y se acabó la trampa.

![El mejor conductor con cada forma de calificar](resultados/experimento.gif)

*Los tres en la misma pista nueva. Los rayos amarillos son sus sensores.*

| Cómo se califica | Pistas nuevas completadas | Vueltas por prueba |
|---|---|---|
| Solo llegar lejos | 1,708 de 2,000 (85%) | 2.36 |
| + castigo por acercarse | 1,600 de 2,000 (80%) | 2.26 |
| **+ prohibido estacionarse** | **2,000 de 2,000 (100%)** | 2.26 |

De 85% a 100%, a cambio de ser 4% más lento. La lección: **la evolución te da lo que mides, no lo que querías.**

![Resultados de los 10 conductores de cada forma de calificar](resultados/experimento.png)

## El conductor final en pistas que nunca vio

![El conductor final en 8 pistas nuevas](resultados/pistas.gif)

## Cómo funciona

**Ve.** Cinco sensores miden qué tan lejos está la pared, de −60° a 60°.

**Decide.** Junta 7 entradas (los 5 sensores, su velocidad y un 1 fijo), las multiplica por sus pesos y saca 2 decisiones: volante y acelerador. 7 × 2 = 14 números.

```python
volante = np.tanh(np.dot(pesos_volante, entradas))
acelerador = np.tanh(np.dot(pesos_acelerador, entradas))
```

**Evoluciona.** En cada generación, los 10 mejores pasan intactos y tienen 50 hijos: copias con un cambio al azar en cada número.

```python
cambios = rng.normal(0, MUTACION, (N_HIJOS, N_PESOS))
return padres + cambios
```

## Cómo se midió

- Cada forma de calificar se repitió con 10 semillas. Las tres usan las mismas pistas de entrenamiento y los mismos coches iniciales.
- Cada conductor entrenó en 4 pistas. El porcentaje de la tabla viene de otras 200 que no se usaron para nada más; las vueltas y la gráfica, de 50 pistas nuevas con las que encontré la trampa.
- "Completar" es dar al menos una vuelta en 500 pasos. Las vueltas por prueba solo cuentan las pistas completadas.
- Las animaciones usan la semilla 4, elegida porque empieza muy mal y el aprendizaje se nota. En otras semillas, algún coche al azar ya daba una vuelta desde el inicio.
- La pista de la segunda animación es una de las 2, de 50, donde falla ese primer conductor.
- Todas las pistas tienen el mismo ancho y se generan igual. No probé pistas más angostas ni curvas más cerradas.

## Correrlo

```powershell
git clone https://github.com/DavidR935/Zero_to_Driver.git
cd Zero_to_Driver
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

| Comando | Qué hace |
|---|---|
| `.venv\Scripts\python etapa5.py` | Evoluciona conductores y muestra el antes y el después |
| `.venv\Scripts\python etapa6.py` | Prueba al mejor en 50 pistas nuevas |
| `.venv\Scripts\python experimento.py` | Repite el experimento completo |
| `.venv\Scripts\python validacion.py` | Repite la prueba de las 200 pistas |
| `.venv\Scripts\python animacion.py` | Genera las animaciones |
| `.venv\Scripts\python -m pytest` | Corre las pruebas |

## Cómo lo construí

Lo hice en 7 etapas para entender cada pieza: [la ruta completa](docs/ruta.md). Yo escribí las funciones clave: la pista, el movimiento y los choques, los sensores, el cerebro, la selección, la mutación y las calificaciones del experimento. Usé Claude para la base del proyecto: las pruebas, las gráficas y animaciones, y la simulación rápida.

La idea original viene de "Project 02: Evolve a Driver", una publicación de NEURON. El experimento es propio.
