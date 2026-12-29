# Ruta del proyecto

**Meta:** entender y construir un conductor que evoluciona, y publicarlo con resultados propios.

**Forma de trabajo:** en cada etapa se ve la idea, David escribe la pieza clave, corre la prueba, mira el resultado y lo explica con sus palabras. Claude prepara lo repetitivo y da pistas. Cada etapa termina en un commit de David.

## Decisiones

- Python con NumPy; Matplotlib solo para dibujar.
- Pista: curva cerrada de 300 puntos, radio medio 10 y medio ancho 1.
- 14 números = 7 entradas (5 sensores, velocidad, constante 1) × 2 salidas (volante, acelerador). Es nuestra interpretación: la publicación no detalla sus entradas.
- Evolución: 60 coches, 10 élite, mutación normal de 0.25, 30 generaciones, 4 pistas para entrenar y 50 distintas para probar.
- Se publican los números que salgan de este código, no los de la publicación.

## Etapas

| # | Pieza que escribe David | Se comprueba con |
|---|---|---|
| 1 | `radio_pista(rng, theta)` y `polar_a_xy(theta, r)` | Pruebas y 4 pistas dibujadas |
| 2 | Mover el coche con ángulo y velocidad; detectar el choque | Va derecho, gira y choca donde debe |
| 3 | Medir 5 distancias a los bordes | Un caso con distancia conocida |
| 4 | De 7 entradas a 2 salidas con 14 pesos | Pesos en cero dan salida cero |
| 5 | Aptitud, élite e hijos | La mejor aptitud no empeora en las pistas de entrenamiento |
| 6 | Medir en 50 pistas nuevas | Cuántas completan al menos una vuelta |
| 7 | Un experimento propio, la animación y el README final | Resultados con varias semillas |

## Fuera de alcance

Física realista, varios coches que choquen entre sí, redes grandes y librerías de aprendizaje automático.
