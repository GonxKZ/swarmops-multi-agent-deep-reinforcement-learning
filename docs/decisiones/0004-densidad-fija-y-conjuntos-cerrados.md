# 0004. Densidad fija y conjuntos cerrados

Diciembre de 2026. Aceptada.

## El problema

SwarmOps tiene que decir si unos robots que han aprendido en unos almacenes saben trabajar en otros. Es fácil contestar mal:

- **Midiendo donde no hay tráfico.** Con 4 robots, en el mapa `tiny` de RWARE hay uno por cada 20 casillas de pasillo y casi no se encuentran. Ahí, el que no sabe ceder el paso parece tan bueno como el que sabe.
- **Midiendo en lo que ya se ha visto.** Una política puede aprenderse un plano de memoria, y no le engaña que se lo giren, que se lo enseñen en un espejo o que tenga una estación más.
- **Cambiando la prueba.** Si los planos se eligen después de ver los resultados, o se usan para ajustar, la prueba dice lo que uno quiere.

## La decisión

**El tamaño se elige por densidad.** Lo que cuenta es cuántos robots hay por casilla de pasillo, y no cuántos hay. El bloque principal lleva 12 en planos de 72 a 88 casillas: entre 0,14 y 0,17 robots por casilla. Antes de escribir este código se probó con un prototipo de planificador cuánto cuesta estorbarse, comparando con el mismo reparto y robots que se atraviesan. Con 0,05 robots por casilla (`tiny` con 4) se perdía un 4 % de las entregas; con 0,15 (`tiny` con 12), un 13 %. Son 20 y 10 episodios de un prototipo: sirvieron para elegir y no son un resultado de SwarmOps.

**Los conjuntos se cierran antes de entrenar nada.** En el repositorio están los números de cada plano y su huella, y el CI los vuelve a sortear y los compara en cada cambio. Un conjunto de prueba no se abre si quien lo pide no dice que ya ha terminado de decidir.

**Unos mismos bloques están en un solo conjunto.** Se comparan sin contar las estaciones ni los cargadores, y también girados y en un espejo. En lo que sirve para medir, además, no se repiten.

**El sorteo va por grupos.** De los 1.716 planos distintos que tienen ese tamaño y al menos 32 estanterías, 1.515 tienen dos columnas de bloques. Sorteando entre todos, los conjuntos serían casi iguales entre sí. Por eso se llenan por turnos, con un plano de cada grupo de (columnas, filas) de bloques. Tres grupos, 2 × 2, 3 × 3 y 4 × 2, solo están en la mitad de `test-family`. Esa mitad mide qué pasa con una distribución que nadie ha visto, y la otra, con planos nuevos de las conocidas.

**El orden del sorteo sale de un hash** de los números de cada plano. Python [no promete](https://docs.python.org/3/library/random.html#notes-on-reproducibility) que `random.shuffle` dé lo mismo en todas sus versiones, y estos conjuntos tienen que salir iguales dentro de años.

## Lo que cuesta

- El resultado principal vale para una densidad. Para otras están `scale-*`, `test-large` y los `*-dense`.
- Los planos se parecen: todos tienen bloques de dos estanterías de ancho y las estaciones en un lado. `test-shape` se sale de ahí, pero son 8.
- Hay grupos con muy pocos planos distintos. Los que no llegan a diez, 27 planos entre todos, van enteros a `train`, porque no dan para repartirlos.
- Un error en un conjunto no se puede arreglar cuando ya se ha entrenado con él. Habría que hacer otro, con otro nombre, y repetir lo que se midió.

## Lo que se descartó

- **Fijar solo el número de robots.** En los planos grandes no se encontrarían y en los pequeños no podrían moverse, y la media no diría nada de ninguno.
- **Sortear planos nuevos en cada entrenamiento.** Habría más variedad, pero dos entrenamientos no habrían visto lo mismo, y no se podría comprobar que la prueba no se ha usado.
- **Exigir solo que la huella no se repita.** Es lo que se decidió al principio. Al sortear así, 6 de los 32 planos de `test-family` y 4 de los 16 de `validation` tenían los mismos bloques que uno de `train`, con una o dos estaciones más o menos.
- **Un archivo por plano.** Son 232. Con un archivo por conjunto y una línea por plano, se ve de un vistazo qué hay.
- **Guardar el dibujo en lugar de los números.** Diría qué se juega, pero no de dónde ha salido. Los números y la huella dicen las dos cosas.
