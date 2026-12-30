# 0006. Un episodio es su receta y lo que pasó, y se ve en un solo HTML

Diciembre de 2026. Aceptada.

## El problema

Un número de entregas no dice por qué se atasca un almacén: hay que ver el episodio. Y quien lo ve tiene que poder comprobar que es el que se jugó, y no un dibujo que se le parece. También tiene que poder verlo alguien que no ha instalado nada.

## La decisión

**El archivo lleva la receta y lo que pasó.** La receta son las reglas, las semillas, el mapa y todas las acciones: con eso, un simulador vuelve a jugar el episodio. Como la dinámica solo usa enteros, tiene que salir idéntico. Cada 50 pasos hay una huella del estado, 16 cifras hexadecimales que cambian si cambia algo, y `swarmops replay verify` dice en qué paso se separan. Lo que pasó son los pedidos y seis columnas: casilla, orientación, carga, destino, sucesos y energía de cada robot en cada paso.

**El visor no simula.** Dibuja las columnas. Si jugara la receta, haría falta otro simulador en el navegador, y habría que demostrar que coincide con el de Python.

**Una fila por robot y magnitud, y en ella diferencias.** Es lo que mejor se comprime. Con 16 robots que casi no paran (avanzan en el 78 % de los pasos), 500 pasos y JSON comprimido con gzip, el mismo episodio ocupa:

| Cómo se escribe lo que pasó | Bytes |
|---|---:|
| No se escribe: solo la receta | 2.121 |
| **Filas con el primer valor y después las diferencias** | **11.802** |
| Filas con los valores tal cual | 12.509 |
| Un objeto por robot y paso | 34.455 |

Las diferencias ahorran poco, entre un 6 y un 16 % según el mapa. Lo que cuenta es no repetir el nombre de cada campo en cada paso.

**El visor es un solo HTML y se guarda ya construido** en `src/swarmops/replay/viewer.html`. El navegador no deja que una página abierta desde el disco lea otros archivos, así que los episodios van dentro. Con el estilo y el programa también dentro, hay un solo archivo que enviar. Y quien instala el paquete de Python no tiene por qué tener Node. El CI lo vuelve a construir y falla si no sale el mismo.

**Un episodio puede venir de cualquiera.** Python y el visor lo comprueban entero antes de usarlo, paran a los 32 MB descomprimidos y rechazan lo mismo con las mismas palabras: `viewer/tests/broken.json` tiene los casos, y lo leen las pruebas de los dos. En la página, lo que dice un archivo solo se escribe como texto, y una regla suya (`Content-Security-Policy`) impide ejecutar nada más y pedir nada a la red.

**Qué episodio se enseña lo decide una regla.** `replay record --rows` elige el mejor, el de la mediana o el peor de un archivo de resultados. Enseñar uno escogido a mano no demuestra nada.

## Lo que cuesta

- Las columnas ocupan más que la receta. Se pueden volver a calcular, pero solo con el programa que jugó el episodio.
- Si cambian las reglas, cambia su versión, y `verify` ya no puede repetir los archivos viejos: lo dice y se niega. El visor los sigue enseñando.
- Quien toque `viewer/` tiene que construir el HTML y añadirlo al commit. También una actualización de dependencias que lo cambie.
- Las comprobaciones están escritas dos veces, en Python y en TypeScript. Los tipos no: salen los dos de `contracts/replay.py`, a través de un esquema JSON.
- Un lienzo no le dice nada a un lector de pantalla. Todo lo que se dibuja se cuenta también con palabras, y eso es código que hay que mantener.
- Solo se prueba en Chrome.

## Lo que se descartó

- **Guardar solo la receta.** Es lo que menos ocupa, pero el visor tendría que simular, y un episodio de unas reglas viejas no se podría ver.
- **Guardar solo lo que pasó.** Nadie podría comprobarlo.
- **Un vídeo.** No se puede seguir a un robot, ni preguntarle por qué no avanza, ni poner dos episodios en el mismo paso.
- **Un servidor local.** Hay que arrancarlo, y lo que enseña no se puede enviar a nadie.
- **Una biblioteca de interfaz o de gráficos.** Para una página con un plano, una tabla y unos botones, sería más código ajeno que propio.
