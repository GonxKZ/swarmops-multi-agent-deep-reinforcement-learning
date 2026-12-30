# 0005. La unidad es la semilla de entrenamiento

Diciembre de 2026. Aceptada.

## El problema

Una red se entrena una vez con cada semilla, y con otra semilla sale otra red. Después se juegan con ella cientos de episodios. ¿Cuántos datos hay: tantos como episodios o tantos como redes?

La respuesta cambia lo que se puede decir. Con diez semillas y 320 escenarios hay 3.200 episodios, y un intervalo que los trate como si no tuvieran nada que ver entre sí sale estrechísimo. Pero los 320 de una semilla los ha jugado la misma red, y los diez que caen en el mismo plano comparten lo fácil o lo difícil que es ese plano. Lo que se quiere saber es qué pasaría al entrenar otra vez, o en otro almacén, y de eso hay diez muestras y no 3.200.

Se puede medir. Se inventan resultados con una media conocida y con variaciones como las que se esperan aquí, se calcula el intervalo del 95 % de tres maneras y se cuenta cuántas veces cae dentro el valor verdadero. Tendrían que ser 95 de cada 100:

| Semillas | Contando episodios | Contando semillas | Sorteando semillas y planos |
|---|---|---|---|
| 3 | 35 % | 91 % | 90 % |
| 5 | 32 % | 83 % | 92 % |
| 10 | 23 % | 69 % | 94 % |

Son 1000 experimentos en cada fila, con 20 planos y cuatro episodios en cada uno. Las desviaciones, sobre una media de 1, son 0,10 entre semillas, 0,25 entre planos, 0,08 de cada semilla con cada plano y 0,15 entre episodios. Son supuestos: cuando haya redes entrenadas habrá que cambiarlos por los suyos.

La primera columna sortea episodios sueltos. La segunda es el intervalo de la t de Student con la media de cada semilla, y que acierte menos cuantas más semillas hay no es un error. Habla de esos 20 planos: entrenar más redes dice cada vez mejor qué pasa en ellos, y nada nuevo de los demás.

## La decisión

**De cada semilla sale un número**, la media de sus episodios, y con esos números se compara:

- Dos métodos entrenados por separado, con la prueba de Welch, que no supone que varíen lo mismo.
- Las mismas redes usadas de dos maneras, con la t pareada: cada semilla se compara consigo misma.
- Una red y un planificador, restando a cada semilla lo que consigue el planificador en esos mismos escenarios, que es siempre lo mismo.
- Dos planificadores, plano a plano. No se entrenan, así que lo único que puede cambiar es el almacén. Si solo hay un plano, escenario a escenario.

**Para hablar de almacenes nuevos se sortean a la vez las semillas y los planos** ([Owen](https://arxiv.org/abs/0712.1111)), 10.000 veces, y cada plano va con todos sus episodios. Todos los métodos reciben los mismos planos en cada sorteo, porque lo que se compara es cómo lo hace cada uno en el mismo sitio.

**Se responde una de tres cosas.** Hace falta un margen: la diferencia más pequeña que importa.

| Respuesta | Cuándo |
|---|---|
| Hay diferencia | El intervalo entero queda más allá del margen |
| Son equivalentes | El intervalo cabe dentro del margen, a los dos lados del cero |
| Los datos no bastan | Lo demás, también si se sabe que la diferencia no es cero pero no si importa |

La equivalencia se comprueba con dos contrastes, uno a cada lado, que es lo mismo que mirar si el intervalo del 90 % cabe dentro. Con varias comparaciones a la vez, cada una usa el nivel que le toca en la corrección de Holm.

**Si a un método le falta un escenario, no se compara.** Ni tampoco si la medida no está definida en algún episodio.

## Lo que cuesta

- Entrenar una red cuesta horas y jugar un episodio, segundos. Contar redes obliga a gastar donde duele: diez semillas en lo principal y cinco en lo demás.
- Con cinco semillas solo se ven diferencias grandes. Para verla cuatro de cada cinco veces, tiene que ser el doble de la desviación entre semillas; con diez, 1,3 veces. La respuesta será a menudo que los datos no bastan, y es lo que hay que decir.
- La prueba exacta de permutación va al lado de la de Welch para ver si las dos dicen lo mismo. Con tres semillas por método no puede bajar de 0,10, así que ahí no sirve para decidir.

## Lo que se descartó

- **Contar episodios.** En la tabla se ve lo que pasa.
- **Quitar las semillas que no aprenden.** Cuentan, con las entregas que consigan, aunque sean cero. Si no, se estaría midiendo cómo va el método cuando va bien.
- **Comparar solo los escenarios que tengan los dos.** Es cómodo cuando una evaluación se ha quedado a medias, y puede dejar fuera justo los difíciles.
- **Decir «no hay diferencia significativa».** No distingue entre dos métodos iguales y un experimento demasiado pequeño.
- **Una prueba para cada tipo de medida.** Las medias de cientos de episodios se parecen bastante a una campana. Para lo que no se parezca está la permutación, que no supone nada.
