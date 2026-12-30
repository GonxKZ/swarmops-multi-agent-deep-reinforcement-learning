# Ficha de los mapas y de los conjuntos

Son planos de almacén dibujados por un programa y listas cerradas de partidas que se juegan en ellos. No salen de ningún almacén real ni llevan datos de nadie. Están en `src/swarmops/maps`, con la misma licencia que el código; `swarmops maps show` los enseña y [mapas.md](../mapas.md) cuenta cómo añadir otros.

## Qué hay

<!-- conjuntos -->

| Conjunto | Planos | Robots | Partidas | Para qué |
|---|---|---|---|---|
| `train` | 128 | 12 | 999.936 | Entrenar |
| `train-one` | 1 | 12 | 1.000.000 | Entrenar solo en el primero de `train`: dice qué aporta ver muchos planos |
| `train-maps` | 32 | 12 | 320 | Medir en planos de `train`, con otras salidas y otros pedidos. Comparado con `test-family`, dice cuánto se pierde al cambiar de plano |
| `validation` | 16 | 12 | 32 | Decidir: curvas, ajustes y qué versión se queda |
| `test-family` | 32 | 12 | 320 | **El resultado principal** |
| `test-shape` | 8 | 12 | 320 | Ver si lo aprendido sirve con estaciones en dos lados, bloques que faltan y pilares |
| `test-large` | 8 | 24 | 320 | Ver si sirve en un almacén el doble de grande, con el mismo tráfico |
| `train-dense` | 16 | 32 | 1.000.000 | Entrenar donde hay más tráfico |
| `train-dense-*` | 16 | 4, 8 y 16 | 1.000.000 | Llegar ahí por etapas, cada vez con más robots |
| `validation-dense` | 4 | 32 | 32 | Decidir en esos entrenamientos |
| `test-dense` | 8 | 32 | 320 | Medirlos |
| `test-dense-08` | 8 | 8 | 320 | Medir lo mismo con menos robots |
| `scale-*` | 1 | 4, 8, 16, 24, 32, 40 y 48 | 20 | Ver hasta cuántos robots aguanta cada método en un mismo plano, `test-dense-000`, de 144 casillas de pasillo y 126 estanterías |
| `battery` | 8 | 12 | 80 | Repartirse los cargadores. Son los ocho primeros de `validation`, con cargadores en las esquinas |
| `faults` | 8 | 12 | 80 | Aguantar averías y sensores que fallan, sin poder seguir de cerca al de delante. Son esos mismos ocho, sin cargadores |
| `rware-tiny-2*` | 1 | 2 | 320 | Compararse con lo publicado, con las reglas de RWARE. Los que acaban en `-hard` tienen la mitad de pedidos abiertos |
| `rware-tiny-4*` | 1 | 4 | 320 | Lo mismo |
| `rware-small-4*` | 1 | 4 | 320 | Lo mismo |
| `tune-tiny-4` | 1 | 4 | 32 | Decidir para `rware-tiny-4` sin tocar sus partidas |
| `fixed-orders-*` | 1 | 1, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44 y 48 | 20 | Medir la congestión en el mapa `small`: siempre hay 24 pedidos abiertos, haya los robots que haya |
| `demo` | 1 | 2 | 4 | Enseñar el programa y probar que funciona |

<!-- /conjuntos -->

Las partidas de los `train` son tantas que ningún entrenamiento las gasta. Todas duran 500 pasos y, salvo en `fixed-orders-*` y en los `-hard`, hay tantos pedidos abiertos como robots.

Faltan a propósito los `open-*`, donde los pedidos llegan solos. Su ritmo es una parte de lo que puede entregar el planificador, así que se fija al medirlo.

## Cómo se hicieron

1. El generador escribe todos los planos que salen de combinar de 2 a 7 columnas de bloques, de 1 a 4 filas de 2 a 8 casillas de alto, pasillos de 1 o 2 casillas entre columnas y de 2 a 4 estaciones en el lado de abajo.
2. Se queda con los que tienen el tamaño que se busca. Para 12 robots, de 72 a 88 casillas de pasillo y 32 estanterías o más: son 1.716. Para 24 y 32, de 144 a 176 casillas y 64 estanterías o más.
3. Los ordena por el SHA-256 de sus números y va llenando cada conjunto por turnos, con uno de cada grupo de (columnas, filas) de bloques. Sin turnos, casi todos tendrían dos columnas, como 1.515 de esos 1.716.
4. Se salta los que tienen los mismos bloques que otro que ya está en un conjunto distinto, tengan las estaciones que tengan y también girados o en un espejo. En lo que sirve para medir, tampoco los repite dentro del mismo.

Los de `test-shape` salen de los mismos tres grupos que `validation`. Llevan otra fila de estaciones arriba, uno o dos bloques menos y de dos a cuatro muros de una casilla, en cada plano en otros sitios. Se descartan los que dejan a un robot encerrado o una estantería fuera de alcance.

Los cuatro de RWARE salen del mismo generador, y una prueba los compara casilla a casilla con los del paquete.

## Qué grupos hay en cada conjunto

El primer número son las columnas de bloques y el segundo, las filas.

<!-- grupos -->

| Conjunto | 2 × 1 | 2 × 2 | 2 × 3 | 2 × 4 | 3 × 2 | 3 × 3 | 3 × 4 | 4 × 1 | 4 × 2 | 4 × 3 | 4 × 4 | 5 × 1 | 5 × 2 | 5 × 3 | 5 × 4 | 6 × 1 | 6 × 2 | 6 × 3 | 6 × 4 | 7 × 2 | 7 × 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `train` | 3 |  | 34 | 34 | 33 |  |  | 6 |  |  |  | 9 | 3 |  |  | 6 |  |  |  |  |  |
| `train-maps` |  |  | 11 | 11 | 10 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `validation` |  |  | 5 | 6 | 5 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `test-family` |  | 6 | 5 | 6 | 5 | 5 |  |  | 5 |  |  |  |  |  |  |  |  |  |  |  |  |
| `test-shape` |  |  | 3 | 3 | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `train-dense` |  |  | 1 | 1 | 1 |  | 1 |  |  | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| `validation-dense` |  |  |  | 1 |  |  | 1 |  |  |  | 1 |  |  | 1 |  |  |  |  |  |  |  |
| `test-dense` |  |  | 1 | 1 |  |  | 1 |  |  | 1 | 1 |  |  | 1 | 1 |  |  | 1 |  |  |  |
| `test-large` |  |  | 1 | 1 |  |  | 1 |  |  | 1 | 1 |  |  | 1 | 1 |  |  | 1 |  |  |  |

<!-- /grupos -->

- Los grupos 2 × 2, 3 × 3 y 4 × 2 solo están en la segunda mitad de `test-family`, los planos del 016 al 031. Por eso su resultado hay que darlo también por mitades: la primera mide en planos nuevos de grupos conocidos y la segunda, en grupos que nadie ha visto.
- Los 128 planos de `train` salen de 89 disposiciones de bloques: algunas se repiten con otras estaciones. Dentro de los conjuntos que miden no se repite ninguna.

## Qué representan y qué no

Son almacenes de estanterías móviles vistos desde arriba y divididos en casillas iguales, como el de RWARE pero con más formas. Faltan muchas cosas de uno de verdad:

- **Los pedidos se reparten por igual** entre todas las estanterías. En un almacén real unas se piden mucho más que otras, y se ponen cerca de las estaciones.
- **No hay sentidos únicos, puertas, personas ni zonas reservadas**, y todas las casillas de almacenamiento empiezan con su estantería.
- **Un paso dura 5 segundos porque lo supone [TA-RWARE](https://github.com/uoe-agents/task-assignment-robotic-warehouse/blob/6109c33/scripts/run_heuristic.py)**, no porque se haya medido. Solo afecta a los pedidos por hora.
- **La batería y las averías están puestas a mano.** En `battery` caben 600 unidades, la mitad de lo que gasta un robot en una partida si nadie le estorba, para que todos tengan que ir a cargar. Se midió con `ghost` y `nearest` en una partida por plano: entre 1.123 y 1.311 por robot. En `faults`, cada robot se avería en cada paso con probabilidad 0,002, más o menos una vez por partida, y tarda 20 pasos en volver; además, una de cada veinte casillas que debería ver le sale en blanco.

No sirven para saber cuánto entregaría un almacén real, ni para decir nada de otra densidad de robots que las suyas. Tampoco para compararse con lo publicado, salvo los `rware-*`.

## Cómo se mantienen separados

Cada conjunto dice para qué es, y el programa lo hace cumplir: uno de prueba no se abre sin decir que ya se ha terminado de decidir, y `swarmops maps check` falla si unos mismos bloques están en dos de `train`, `validation` y `test`, o si dos conjuntos comparten partidas. El CI lo ejecuta en cada cambio.

No se cambian. Si uno tuviera un error, se haría otro con otro nombre. El motivo está en la [decisión 0004](../decisiones/0004-densidad-fija-y-conjuntos-cerrados.md).
