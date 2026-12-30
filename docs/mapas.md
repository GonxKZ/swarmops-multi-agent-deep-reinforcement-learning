# Mapas y conjuntos de escenarios

Un **plano** dice qué hay en cada casilla del almacén. Un **conjunto** es una lista cerrada de partidas: sobre qué planos, con cuántos robots, con qué reglas y con qué números al azar. Los dos son archivos TOML de `src/swarmops/maps`. Para añadir uno basta con guardarlo; no hay ninguna lista que tocar.

```sh
uv run --no-sync swarmops maps show              # los conjuntos que hay
uv run --no-sync swarmops maps show validation   # los planos de uno
uv run --no-sync swarmops maps show train-007    # un plano
uv run --no-sync swarmops maps check             # revisa todos los archivos
```

Cómo se hicieron los que vienen con el programa y para qué sirve cada uno está en su [ficha](fichas/mapas.md).

## Añadir un plano

Se puede dibujar: `X` es una estantería, `G` una estación, `C` un cargador, `#` un muro y `.` un pasillo.

```toml
# src/swarmops/maps/plans/docks.toml
rows = [
  "..........",
  "G.XX..XX.G",
  "G.XX..XX.G",
  "..........",
  "..C.##.C..",
]
```

O se pueden dar unos pocos números para que lo dibuje el generador:

```toml
# src/swarmops/maps/plans/yard.toml
columns = 3
heights = [2, 3]
stations = 3
chargers = 2
missing = 1
```

```text
$ uv run --no-sync swarmops maps show yard
..........
.XX.XX....
.XX.XX....
..........
.XX.XX.XX.
.XX.XX.XX.
.XX.XX.XX.
..........
C..GGG...C
plan yard, 10 x 9: 64 cells of aisle, 26 shelves, 3 stations, 2 chargers, 0 walls
columns 3, heights (2, 3), stations 3, chargers 2, missing 1
fingerprint 9acc62804ca875bdec2835c31b56ed0cd27a15042e8e39ea275c61efe9ea4212
```

Cada bloque tiene dos estanterías de ancho y pasillo alrededor. Lo demás se elige:

| Clave | Qué es | Si no se pone |
|---|---|---|
| `columns` | Columnas de bloques, de 2 a 7 | Hace falta |
| `heights` | Alto de cada fila de bloques, de arriba abajo: hasta cuatro filas, de 2 a 8 casillas | Hace falta |
| `aisle` | Ancho del pasillo entre dos columnas, 1 o 2 casillas. Entre dos filas siempre es 1 | 1 |
| `stations` | Estaciones en el centro de la última fila, de 2 a 4 | 2 |
| `two_sided` | Una fila más con otras tantas, arriba | No |
| `gap` | Quita el bloque del centro de la fila más cercana a las estaciones, como en los mapas de RWARE. Pide un número impar de columnas | No |
| `chargers` | Cargadores en las filas de las estaciones, desde las esquinas hacia dentro | 0 |
| `missing` | Bloques que se quitan | 0 |
| `pillars` | Muros de una casilla repartidos por los pasillos | 0 |
| `seed` | Decide qué bloques faltan y dónde caen los muros | 0 |

En un solo archivo caben muchos planos, uno por línea: `yard-2 = { columns = 2, heights = [3, 3] }`. Así está escrito `plans/train.toml`, con 128. El nombre de cada uno es entonces el que tiene delante, no el del archivo. No puede repetirse, y solo lleva minúsculas sin acento, cifras y guiones.

### Qué se le exige

`maps check` rechaza un plano, y dice en qué casilla falla, si

- una estantería no toca ningún pasillo, porque nadie podría sacarla; o
- desde alguna casilla, un robot cargado no puede llegar a todas las estaciones con las demás estanterías en su sitio. Eso incluye los rincones de pasillo cerrados: un robot puede empezar en cualquier casilla, y ahí se quedaría encerrado.

`maps show` hace la misma comprobación con el plano que enseña.

## Añadir un conjunto

```toml
# src/swarmops/maps/suites/yards.toml
split = "validation"
maps = ["docks", "yard"]
fingerprints = [
  "3e71bb4792b721d4681c82ac11cb78b3f60b144ab5b40702758afdf31b6f736e",
  "9acc62804ca875bdec2835c31b56ed0cd27a15042e8e39ea275c61efe9ea4212",
]
episodes_per_map = 8
first_env = 2_900_000

[rules]
robots = 3
open_orders = 3
```

El nombre del conjunto es el del archivo, y sirve también para la carpeta donde se guardan sus resultados. Por eso solo lleva minúsculas sin acento, cifras y guiones.

Las huellas son las que enseña `maps show`. Si alguien cambia un plano, la suya deja de coincidir y el conjunto no se abre: nadie compara sin querer dos almacenes distintos.

En `[rules]` se puede cambiar cualquier regla de `Rules`, en `contracts/simulation.py`. En cada plano tiene que haber al menos tantas estanterías como robots y pedidos abiertos juntos.

Cada partida tiene un **número de almacén**. Con las dos semillas del conjunto, `seed` y `demand_seed`, decide todo su azar: las salidas, los empates, los pedidos. La primera lleva el de `first_env` y las demás, los siguientes: una por plano, y vuelta a empezar. El número dice además para qué es la partida:

| `split` | Para qué | Números de almacén |
|---|---|---|
| `train` | Entrenar | De 0 a 1.999.999 |
| `validation` | Decidir: curvas, ajustes, qué versión se queda | De 2.000.000 a 2.999.999 |
| `calibration` | Medir el almacén, o compararse con lo publicado | De 2.000.000 a 2.999.999 |
| `test` | Dar el resultado. Se mira una vez, al final, y con él no se decide nada | De 3.000.000 a 3.999.999 |
| `demo` | Enseñar el programa | De 4.000.000 a 4.999.999 |

Dos conjuntos no pueden usar el mismo número con la misma semilla, porque compartirían el azar. `maps show` dice dónde empieza cada uno y con qué semilla. Las mismas partidas con otro número de robots son otro conjunto, que lo lleva al final del nombre con dos cifras: `scale-08`.

`maps check` rechaza un conjunto si

- no conoce alguno de sus planos, o ha cambiado desde que se escribió la huella;
- los robots o los pedidos no caben en alguno;
- sus números de almacén no son los de su `split`, o los usa ya otro conjunto con la misma semilla;
- uno de sus planos está también en otro de `train`, `validation` y `test`, aunque sea girado o visto en un espejo; o
- entrena o decide con los grupos de bloques que están reservados para la prueba.

## Los conjuntos cerrados

Los que vienen con el programa, salvo `demo`, los escribe `swarmops maps build` a partir de `src/swarmops/maps/sets.py`. Se cerraron antes de entrenar nada, y no se cambian: quien toque uno ya no puede comparar lo que mida con lo que se midió antes. Por eso `maps check` los vuelve a sortear y los compara con los archivos. La [decisión 0004](decisiones/0004-densidad-fija-y-conjuntos-cerrados.md) cuenta por qué son así.
