# Qué se mide y cómo

De cada episodio se guarda todo: dónde está cada robot en cada paso, qué ha hecho, qué ha pasado y qué pedidos había. Las medidas se calculan después, con ese registro y nada más. No saben quién movía los robots, así que no pueden favorecer a nadie.

`swarmops evaluate` calcula todas las de esta página y las escribe en una línea por episodio. Cada familia es un archivo de `src/swarmops/evaluation/metrics/`; añadir otra es añadir un archivo.

En las fórmulas, **T** son los pasos del episodio, **N** los robots y **D** los pedidos entregados. Un **paso de robot** es un robot durante un paso: en un episodio hay T·N.

**Lo que no está definido no aparece.** Si nadie ha entregado nada, no hay espera media que dar, y poner un cero sería inventársela. `evaluate` dice en cuántos episodios existe cada medida, y `compare` se niega a comparar una que falte en alguno: quitar esos episodios favorecería al que menos entrega.

## Entregas

| Nombre | Qué es | Unidad |
|---|---|---|
| `deliveries` | D | pedidos |
| `throughput` | D / T | pedidos por paso |
| `orders_per_hour` | 3600·D / (T·Δt) | pedidos por hora |
| `unreturned` | Entregas de una estantería que nadie había dejado en su sitio desde la entrega anterior, entre D | de 0 a 1 |
| `mean_return` | (D + ΣF) / N | recompensa por robot |
| `potential_return` | ΣF / N | recompensa por robot |

Δt son los segundos que dura un paso, y cada plano dice los suyos. **Los 5 segundos de los planos de este repositorio son un supuesto**, el mismo que hace [TA-RWARE](https://github.com/uoe-agents/task-assignment-robotic-warehouse/blob/6109c33/scripts/run_heuristic.py) en su código. Para comparar valen las entregas, que no dependen de él.

`unreturned` existe porque una segunda entrega de la misma estantería, sin haberla soltado, sale casi gratis. Puede pasar si `Rules.reissue_lifted` está encendido, como en RWARE, y también en circuito abierto, donde un pedido llega sin mirar quién lleva qué.

El retorno es la [recompensa](formulacion.md#recompensa) de cada robot por sus entregas y por acercarse, sumada y sin descontar. F es lo que se cobra por acercarse, γ·Φ(s') − Φ(s), que no cambia qué política es la mejor aunque el potencial cambie con el tiempo ([Devlin y Kudenko](https://eprints.whiterose.ac.uk/75121/2/p433_devlin.pdf)). Va también aparte, para quien entrene con otro peso κ: su retorno es D/N + κ·`potential_return`, o D + κ·`potential_return` si lo que cobra son las entregas de todo el equipo.

**El retorno no sirve para decir quién lo hace mejor.** Con γ = 0,99, un robot parado lejos de su meta cobra en cada paso el 1 % de lo que le falta. En los cuatro escenarios de `demo`, el que acaba sin ninguna entrega es el que más saca de acercarse: 3,94, y los otros, entre 2,52 y 2,64. Para comparar están las entregas.

## Lo que esperan los pedidos

En pasos, salvo donde se dice otra cosa.

| Nombre | Qué es |
|---|---|
| `order_wait_mean`, `order_wait_median`, `order_wait_p95` | Lo que han esperado los pedidos entregados: la media, la mediana y el valor que solo supera el 5 % |
| `order_wait_max` | La espera más larga, contando lo que llevan esperando los que siguen abiertos |
| `orders_open_mean` | Pedidos abiertos a la vez, de media: lo que han esperado todos, entregados o no, entre T |
| `orders_left_open` | Pedidos que quedan sin entregar al acabar |
| `orders_rejected` | Pedidos que llegaron con la lista llena. Solo en circuito abierto |

Las tres primeras solo miran lo que se ha entregado, y por eso salen mejores de lo que son: un pedido olvidado en una esquina no las empeora. Hay que leerlas al lado de `order_wait_max` y `orders_left_open`.

La ley de Little dice que los pedidos abiertos de media son los que llegan por paso por lo que espera cada uno. Es exacta si el sistema empieza y acaba vacío ([Little y Graves](https://www.ic.unicamp.br/~nfonseca/MO648/doc/Little%27s%20Law-Published.pdf)). Un episodio acaba con pedidos abiertos, así que `throughput` × `order_wait_mean` se queda algo por debajo de `orders_open_mean`. En circuito cerrado hay siempre los mismos pedidos abiertos, y entonces la espera media no añade nada: es, casi, esa cantidad entre `throughput`.

## Lo que cuesta

| Nombre | Qué es | Unidad |
|---|---|---|
| `cells_moved` | Casillas que han recorrido entre todos | casillas |
| `cells_per_delivery` | Lo mismo, entre D | casillas por pedido |
| `energy_spent` | Energía que han gastado entre todos | unidades de energía |
| `energy_per_delivery` | Lo mismo, entre D | unidades por pedido |

Los viajes de vuelta también cuentan. La energía solo aparece si el almacén la lleva encendida, y sus costes son números puestos a mano, no medidos en un robot.

## Avances que no salen

| Nombre | Qué es |
|---|---|
| `advances` | Veces que un robot ha pedido avanzar |
| `cancelled` | Veces que no ha podido |
| `cancelled_rate` | `cancelled` / `advances` |
| `cancelled_wall`, `cancelled_shelf` | Había un muro, o iba cargado y había una estantería |
| `cancelled_race` | Otro robot ha entrado antes en la casilla |
| `cancelled_swap` | Los dos querían cambiarse el sitio |
| `cancelled_queue` | La ocupa alguien que no intentaba salir, o al que paraba un muro o una estantería |
| `cancelled_drag` | La ocupa alguien que quería salir y no ha podido por otro robot |

Cada avance anulado tiene una sola causa, y las seis suman `cancelled`. Son los sucesos de [los conflictos](formulacion.md#conflictos). La tasa es la misma que usan [Cardei y otros](https://arxiv.org/abs/2605.06557) en su apéndice C: avances anulados entre avances pedidos.

No se cuentan choques porque no puede haberlos: el almacén impide que dos robots ocupen la misma casilla o se crucen, que son los conflictos de vértice y de intercambio de [Stern y otros](https://arxiv.org/abs/1906.08291). Y una tasa baja no significa que se coordinen bien: a quien no se mueve no se le anula nada.

## Tráfico

Las definiciones son las de Edie, que se usan en carreteras y valen para cualquier trozo de calle durante cualquier rato ([capítulo 1 del curso de la TU Delft](https://ocw.tudelft.nl/wp-content/uploads/Chapter-1-Variables.pdf)). En una zona de C casillas:

```
densidad   k = pasos que los robots pasan en la zona / (C·T)     robots por casilla
flujo      q = avances que salen de sus casillas / (C·T)         avances por casilla y paso
velocidad  v = q / k                                             casillas por paso, de 0 a 1
```

| Nombre | Zona |
|---|---|
| `density`, `flow`, `speed` | Todas las casillas que no son un muro |
| `aisle_density`, `aisle_flow`, `aisle_speed` | Los pasillos de una casilla de ancho, donde dos robots no se pueden cruzar |
| `station_density`, `station_flow`, `station_speed` | Las estaciones y las casillas que las tocan |

Una zona está congestionada cuando hay más robots y pasan menos. Eso no se ve en un episodio: hay que comparar varios con distinto número de robots.

Para saber cuánto se pierde por estorbarse, se juega lo mismo con `--simulator ghost`, donde los robots se atraviesan, y se comparan los dos. Lo que falta para llegar a 1 en la línea `B / A` es lo que se pierde.

`trip_delay` dice cuántas veces más han tardado los viajes terminados que si no hubiera habido nadie en medio. Un viaje de ida va desde que el robot recibe el encargo hasta que lo entrega, y si se lo cambian por el camino, desde el cambio. Uno de vuelta va desde la entrega hasta que suelta la estantería. Lo que habría tardado es `Goals.remaining` al empezar. Los pasos en los que el robot no obedece, porque levanta una estantería, le están sirviendo o está averiado, no son tráfico y no se cuentan.

## Reparto del trabajo

| Nombre | Qué es |
|---|---|
| `jain` | Índice de Jain de las entregas: (Σx)² / (N·Σx²). Vale 1 si todos hacen lo mismo y 1/N si lo hace todo uno |
| `jain_distance`, `jain_energy` | El mismo, con las casillas recorridas y con la energía gastada |
| `jain_chance` | El índice que saldría, de media, si cada pedido le tocara a un robot al azar: D / (D + N − 1) |
| `jain_chance_p5` | El que el azar solo deja por debajo el 5 % de las veces |
| `delivered_by_0`, `delivered_by_1`… | Entregas de cada robot |
| `robot_slope` | Entregas de más por cada número de robot: la pendiente de la recta que mejor pasa por las anteriores |

El [índice](https://arxiv.org/abs/cs/9809099) no se puede leer solo, porque pocos pedidos nunca quedan bien repartidos. Con 20 pedidos y 4 robots, el puro azar da 0,87 de media. Por eso va siempre con lo que daría el azar, y **solo se puede hablar de un reparto injusto por debajo de `jain_chance_p5`**.

Tampoco ve los favoritos: si el robot 0 entrega siempre un poco más que el 3, el índice sigue cerca de 1. Para eso está `robot_slope`, que hay que mirar en muchos episodios.

Lo que hace cada robot se divide entre los pasos en que podía trabajar, sin contar los que está cargando o averiado. Las dos cifras del azar salen de que el índice se puede escribir como D / (D + X), donde X es el estadístico de Pearson. X sigue casi una χ² con N − 1 grados de libertad; la aproximación se compara en las pruebas con todos los repartos posibles, y se desvía menos de 0,02.

## En qué se va el tiempo

`time_idle`, `time_fetch`, `time_deliver`, `time_stow` y `time_charge` son la parte de los pasos de robot que se va en cada tarea: ninguna, ir a por una estantería, llevarla a la estación, devolverla y cargar. Suman 1.

`time_waiting` es la parte en la que un robot con tarea elige esperar. No cuenta a quien no puede obedecer ni a quien quiere avanzar y no le dejan: eso son avances anulados.

## Lo que se tarda en decidir

`decision_ms_median`, `decision_ms_p99` y `decision_ms_max`: milisegundos que tarda el controlador en mover a todos los robots de un almacén.

Solo aparecen con `--batch 1 --threads 1`. Si juegan 32 almacenes a la vez, dividir el tiempo entre 32 no dice lo que tardaría uno. Son las únicas medidas que cambian de una vez a otra y de un equipo a otro: `env.json` guarda el procesador y a qué velocidad iba.

## Robots que no llegan a ningún sitio

| Nombre | Qué le pasa al robot | Desde |
|---|---|---|
| `deadlocks` | **Bloqueo mutuo**: no puede acercarse a su meta aunque todos cooperen, porque espera a un corro de robots que se esperan entre sí | 10 pasos |
| `obstructions` | **Obstrucción**: tampoco, pero a quien espera es a un robot sin tarea que está parado en medio | 10 pasos |
| `jams` | **Atasco**: tiene una tarea y no cambia de casilla, sea por lo que sea | 20 pasos |
| `livelocks` | **Marcha sin progreso**: tiene una tarea y se mueve, pero no se acerca a su meta más de lo que ya ha estado | 40 pasos |

Cada nombre cuenta las rachas que llegan a esa longitud, por cada 1000 pasos de robot. `deadlock_share`, `obstruction_share`, `jam_share` y `livelock_share` son la parte de los pasos de robot que caen dentro de una de ellas.

El detector (`src/swarmops/evaluation/stalls.py`) mira dónde está cada uno y adónde va. No pregunta a la política, porque un robot puede retroceder y deshacer un bloqueo, y saber hacerlo es parte de lo que se mide.

Un robot **espera** cuando todas las casillas que lo dejarían una más cerca de su meta están ocupadas. A partir de ahí:

1. Quien espera a un robot que no espera y tiene algo que hacer deja de contar: ese otro acabará saliendo.
2. Tres o más que se esperan en círculo dejan de contar si se permite seguir de cerca (`Rules.following`), porque pueden avanzar todos a la vez. Dos cara a cara no pueden: tendrían que cruzarse.
3. Se repite hasta que nadie más se libra. De los que quedan, hay bloqueo mutuo para los que forman un círculo y para los que esperan a uno de ellos. Los demás están obstruidos.

Con flechas hacia donde quiere ir cada robot, `P` para uno sin tarea y `·` para una casilla libre:

```
→ ←          → → ← ←        → ↓           → → → ·        → P
             los cuatro     ↑ ←
bloqueo      bloqueo        pueden girar   una cola       obstrucción
mutuo        mutuo                         que avanza
```

El corro de cuatro sí es un bloqueo cuando no se permite seguir de cerca. Todos estos casos, y otros, están dibujados en `tests/evaluation/test_stalls.py`, donde además se compara el detector con otra versión, escrita al pie de la letra, en cientos de situaciones al azar.

En un atasco pueden coincidir varias cosas: quien espera 20 pasos en un bloqueo mutuo está también atascado. Una marcha sin progreso, en cambio, no incluye los atascos. En ninguno de los dos cuenta quien está cargando o trabajando en su sitio, pero sí quien se ha averiado.

Los umbrales son una elección, y están en `Thresholds`: lo bastante largos para que una cola que avanza no cuente. Los resultados que se comparen tienen que llevar los mismos.

## Lo que apunta el controlador

Un controlador puede contar cosas que no se ven en el episodio, como los planes que no ha encontrado. Van con el nombre que él les ponga. Si coincide con el de una medida, es un error.

## Cómo se comparan dos métodos

```sh
swarmops compare CARPETA_A CARPETA_B
```

Los dos tienen que haber jugado los mismos escenarios, uno a uno: el mismo plano, las mismas salidas y los mismos pedidos. Si a uno le falta alguno, no hay comparación.

**La unidad es la semilla de entrenamiento, no el episodio.** Mil episodios de una red dicen muy bien cómo es esa red, y casi nada de lo que saldría al entrenar otra. [La decisión 0005](decisiones/0005-la-unidad-es-la-semilla.md) cuenta por qué y qué pasa si no se hace.

De cada método salen la media, la desviación, el intervalo del 95 % y el valor de cada semilla. De cada diferencia con el primero, esto:

| Línea | Qué dice |
|---|---|
| `with other training seeds` | Entre qué valores está la diferencia que saldría de media al entrenar muchas veces, en estos mismos escenarios: intervalo de Welch, o de la t pareada si las redes son las mismas y solo cambia quien las usa |
| `and with other maps too` | Lo mismo si además cambian los planos: se vuelven a sortear 10.000 veces las semillas y los planos, cada plano con todos sus episodios |
| `B / A` | Qué parte de lo que consigue el primero consigue el otro, también con otras semillas y otros planos |
| `p` | Probabilidad de ver una diferencia así de grande, o más, si no hubiera ninguna. Con varias comparaciones va corregida por Holm. Al lado, la exacta: en qué parte de las formas de repartir los valores entre los dos quedan tan separados como están, o más |
| `answer` | Una de tres respuestas |

Si se comparan varios métodos con el primero, los intervalos se ensanchan para que todas las respuestas juntas fallen como mucho el 5 % de las veces: con tres, cada uno es del 98,33 %.

Las tres respuestas dependen de un **margen**: la diferencia más pequeña que importa. Si no se dice otra cosa, es el 10 % de lo que consigue el primero. Se responde con el intervalo de la primera línea:

- **`different`**: el intervalo entero cae más allá del margen.
- **`equivalent`**: cabe dentro del margen, a los dos lados del cero. Aquí se mira el del 90 %, algo más corto que el que sale en la línea, que es lo mismo que hacer dos contrastes al 5 %, uno por cada lado.
- **`not enough data`**: ni una cosa ni la otra. Puede que se sepa que la diferencia no es cero y no si importa.

«No hay diferencia significativa» no es ninguna de las tres: con pocas semillas sale casi siempre, y no significa que dos métodos sean iguales.

Un planificador no se entrena: en el mismo escenario hace siempre lo mismo. Lo que habría que cambiar para que diera otra cosa es el plano, así que esa es su unidad; si solo hay un plano, lo es cada escenario. Frente a una red, su media en estos escenarios es un número fijo.

Las cuentas están en `src/swarmops/evaluation/statistics/`. Las pruebas las comparan con SciPy, con statsmodels y con la enumeración completa.

## Los archivos

`evaluate` deja dos en su carpeta:

- **`episodes.jsonl.gz`**, una línea por episodio: qué escenario era, quién jugaba y con qué opciones, qué pesos llevaba la red, la huella de las reglas y las medidas, con seis cifras. Varios archivos uno detrás de otro son también un archivo, y así se juntan las semillas de un método: `cat semilla-*/episodes.jsonl.gz > todas.jsonl.gz`.
- **`env.json`**: de dónde sale el resultado. El commit y si había cambios sin confirmar, las bibliotecas, el procesador, el conjunto con las huellas de sus planos, cuántos almacenes jugaban a la vez y cuánto se tardó.

Ninguno lleva rutas del equipo en que se hizo. El mismo partido da las mismas filas, juegue como juegue: ni `--batch` ni `--threads` las cambian, salvo los tiempos.

Un conjunto de prueba solo se abre con `--final`, cuando ya no queda nada que decidir. Entonces `env.json` guarda también el último commit que escribió `experiments/hipotesis.md`. Si las hipótesis no están en un commit tal y como están ahora, no se abre.

## Lo que estas medidas no dicen

- Cuánto tardaría un almacén de verdad. Un robot de aquí avanza una casilla por paso y gira en el sitio, sin acelerar ni frenar.
- Con tres semillas, el intervalo que habla de otros planos ve una diferencia que no existe el 14 % de las veces, y no el 5. [La decisión 0005](decisiones/0005-la-unidad-es-la-semilla.md) trae la tabla.
- `compare` hace una pregunta cada vez. Quien prueba veinte medidas y enseña la que sale bien está haciendo veinte comparaciones, y la corrección no se entera.
