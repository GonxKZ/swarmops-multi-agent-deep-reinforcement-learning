# 0002. Una llamada para muchos almacenes, con pybind11

Diciembre de 2026. Aceptada.

## El problema

Una política aprende jugando millones de pasos. RWARE juega un almacén por llamada y escribe sus reglas en Python, así que el tiempo se va en simular y no en aprender. Pasar las reglas a C++ no basta: si se cruza de un lenguaje a otro una vez por almacén, se tarda más en llamar que en jugar.

Además, quien usa el simulador no quiere objetos. La red, el reparto y los planificadores trabajan con arrays de muchos almacenes a la vez.

## La decisión

**Una llamada juega un paso de todos los almacenes del lote.** Comparten reglas y número de robots; los mapas pueden ser distintos.

**La memoria de lo que sale es de quien llama.** `step` recibe los arrays y escribe en ellos. Suelen ser un tramo del buffer con el que se entrena, y así no hay nada que copiar después. Lo que no se pide no se calcula.

**Nada se convierte.** Un array de otro tipo o de otra forma, o con huecos, es un error que dice qué se esperaba y qué ha llegado. Convertirlo sería escribir en una copia que nadie va a mirar.

**El estado se mira sin copiarlo**, con vistas de solo lectura sobre la memoria del motor. Por eso `State` guarda un array por dato, sin huecos entre almacenes.

**El simulador no se reinicia solo.** La última observación de un episodio se queda hasta que alguien llama a `reset`. Seguir jugando un episodio acabado es un error.

**El enlace no tiene reglas.** `cpp/engine/bind/module.cpp` revisa los arrays, suelta el cerrojo de Python y llama al motor, que no sabe que existe Python. Las pruebas de C++, los sanitizers y el fuzzer usan el motor sin él.

**El módulo sirve para cualquier x86-64.** Quien quiera instrucciones más nuevas compila con `SWARMOPS_MARCH`, y el resultado no cambia.

## Lo que cuesta

- pybind11 necesita un módulo por cada versión de Python, y cada publicación lleva tres.
- Quien llama tiene que preparar los arrays con cuidado. `StepArrays.allocate` lo hace por él.
- Una vista cambia con el paso siguiente. Quien quiera conservarla tiene que copiarla.
- Un lote no mezcla almacenes con distinto número de robots. Para eso hacen falta dos lotes.

## Lo que se descartó

- **nanobind.** Es parecida a pybind11, cada llamada le cuesta menos y un solo módulo sirve para varias versiones de Python. Con cientos de almacenes por llamada, esa diferencia se reparte entre todos. El enlace es un archivo: si algún día pesa, se cambia.
- **Un almacén por llamada**, como en Gymnasium. Esa forma se puede poner encima de esta; al revés, no.
- **Un proceso por almacén**, con memoria compartida. Cada paso esperaría a que el sistema despertara a todos.
- **Reiniciar dentro de `step`.** Pisa la última observación del episodio, que hace falta para aprender del corte de los 500 pasos.
- **Un bloque de memoria por almacén.** Una copia sería mover bytes, pero las vistas tendrían huecos, y la copia solo valdría en un lote con mapas del mismo tamaño.
- **Simular en la tarjeta gráfica.** Los conflictos son listas de largo variable y decisiones, que es lo que peor hace, y la memoria la necesita la red.
