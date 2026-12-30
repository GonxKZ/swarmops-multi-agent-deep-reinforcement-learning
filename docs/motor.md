# El motor

`native` es el simulador que se usa si no se pide otro. Está escrito en C++20, en `cpp/engine`, y juega muchos almacenes en cada llamada. Las reglas son las de [formulacion.md](formulacion.md); aquí se cuenta cómo están escritas, qué memoria usan y cuánto cuestan.

No es él quien decide lo que está bien. Las mismas reglas están escritas otra vez en Python, para que se lean y no para que corran, en `src/swarmops/simulators/warehouse.py`. Si los dos no coinciden, el que está mal es el motor.

```python
import numpy as np

from swarmops.contracts.config import Component
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules, StepArrays
from swarmops.simulators import SIMULATORS

floor = WarehouseMap.from_rows("pasillos", ["......", ".XX.X.", ".XX.X.", "..GG.."])
rules = Rules(robots=3, open_orders=2)
simulator = SIMULATORS.build(Component(name="native"))(rules, Batch(envs=64), [floor])

out = StepArrays.allocate(envs=64, robots=3, sensor_range=rules.sensor_range)
simulator.reset(out)
simulator.step(np.ones((64, 3), np.uint8), out)  # todos avanzan
print(out.events[0], simulator.state.cells[0])
```

La memoria de `out` es de quien llama, y el motor escribe en ella. `simulator.state` son vistas de solo lectura sobre la del motor: cambian con el paso siguiente, así que hay que copiar lo que tenga que durar. Un array de otro tipo, de otra forma o con huecos entre sus números es un error y no se convierte, porque el resultado se escribiría en la copia y nadie lo vería.

## Un paso

![Qué pasa dentro de un paso del motor](diagramas/motor.svg)

Cada parte de un paso está en su archivo, y toma el almacén como lo deja la anterior.

| Archivo de `cpp/engine/src` | Qué hace |
|---|---|
| `step.cpp` | Ve quién obedece (`listen`), mueve a todos a la vez (`move`), y luego gira, levanta, deja y paga (`work`) |
| `conflicts.cpp` | Decide quién entra en la casilla que quiere (`settle`) |
| `orders.cpp` | Entrega, abre el pedido siguiente y recibe los que llegan solos |
| `counters.cpp` | Suma cada paso de cada robot en una sola columna de sus totales |
| `observe.cpp` | Escribe lo que ve cada robot, qué podría hacer y qué le ha pasado |
| `copies.cpp` | Convierte un almacén en una lista de números, y la revisa al volver |
| `engine.cpp` | Reparte los almacenes entre los hilos y cierra la puerta a un segundo hilo de Python |

En las reglas no hay ningún número con decimales. La energía es un entero, y cada probabilidad entra como un umbral de 64 bits: la avería ocurre si el sorteo queda por debajo. Así ninguna opción del compilador puede cambiar un episodio. Los únicos decimales son los que salen, la recompensa y el vector de RWARE, y no vuelven a entrar.

## Los conflictos, dibujados

`>` `<` `^` `v` son robots vacíos que quieren avanzar. Con una letra, `E` `W` `N` `S` van cargados y `e` `w` `n` `s` están vacíos debajo de una estantería. `x` es una estantería en el suelo y `o`, un robot que espera. A la izquierda, antes del paso; a la derecha, después.

```text
una fila avanza junta                >>.      .>>

uno que espera detiene la fila       >>o.     >>o.

cara a cara no se cruzan,            >><<     >><<
ni los que van detrás

cuatro en círculo giran              >v       ^>
                                     ^<       <v

quien quiere entrar en el            >>v      >^>
círculo espera                       .^<      .<v

en un cruce pasa la fila             >>...    .>>..
más larga                            ..^..    ..^..

vacío, pasa por debajo de            >x.      .e.
una estantería

cargado, no                          Ex.      Ex.

tampoco si quien está debajo         Ee.      Ex>
se va: la estantería se queda

cargados también giran               ES       NE
                                     NW       WS
```

Son algunos de los casos de `tests/simulators/test_drawings.py`, que los juega en la referencia, en el motor y en RWARE 2.0.0.

### Cómo se decide sin mirar a todos con todos

De cada robot que quiere avanzar sale una flecha hacia quien ocupa la casilla que quiere. Como nadie tiene más de una flecha, solo hay dos figuras posibles: filas, que acaban en una casilla libre o en alguien que se queda, y círculos.

1. Se recorre cada fila desde el último robot hacia la cabeza, contando cuántos avanzarían si avanza cada uno. Cuando a un robot le toca compararse con los que quieren su misma casilla, ya se sabe cuántos lleva detrás.
2. Los que no se han podido recorrer así están en un círculo. Si son dos, están cara a cara y ninguno se mueve. Si son tres o más, giran.
3. En cada casilla libre entra el que lleva detrás la fila más larga. En la que deja entra el mejor de los que la querían, y así hasta el final de la fila.

Cada robot se visita un número fijo de veces, así que el coste crece con el número de robots y no con el de parejas.

Si dos filas miden lo mismo, decide `Rules.tie`. Por defecto se sortea: un solo sorteo para todo el paso, mezclado con el número de cada robot. Lo sencillo sería una prioridad que rota, pero entre dos robots de número seguido ganaría casi siempre el mismo: la rotación los adelanta juntos, y solo cambian de orden cuando uno de los dos da la vuelta.

## La memoria

Hay cuatro sitios, y cada uno tiene un dueño.

| Dónde | Qué guarda | Quién escribe |
|---|---|---|
| `Game` | Las reglas, los mapas y lo que cuesta cada acción | Nadie después de construirlo, y por eso los hilos lo leen sin cerrojos |
| `State` | Todo lo que cambia: un array por dato y una fila por almacén | El hilo que juega ese almacén |
| `Notes` | Lo que solo hace falta durante el paso: qué intenta cada robot, adónde y qué le ocurre | Cada hilo tiene la suya |
| `Outputs` | Los arrays de quien llama | El hilo que juega ese almacén, en su parte |

Con E almacenes, A robots, S estanterías y Q pedidos pendientes como mucho, `State` guarda:

| Forma | Datos |
|---|---|
| [E] | episodio, reloj, por dónde va la secuencia, pedidos creados, entregados, rechazados y pendientes, y el primer hueco para uno nuevo |
| [E, A] | casilla, orientación, carga, pasos ocupado y energía de cada robot, con sus totales |
| [E, S] | casilla de cada estantería, desde qué paso se pide, y el primer y el último de sus pedidos |
| [E, Q] | en qué paso apareció cada pedido, y cuál es el siguiente de la misma estantería |
| [E, casillas] | qué robot y qué estantería hay en cada una, y el código que ve un robot |

**No hay punteros.** Los pedidos de una estantería son una lista enlazada, pero los enlaces son posiciones de un array. Añadir uno al final y quitar el más antiguo cuesta siempre lo mismo, y nada se reserva ni se libera durante un paso.

**Un array por dato, y no un bloque por almacén.** Así NumPy y los otros módulos nativos los leen donde están, sin huecos. A cambio, los datos de un almacén no quedan juntos: un paso toca una fila de cada array. No se ha medido cuánto cuesta frente a un bloque.

**Quien solo mira no puede escribir.** Una fila se pide como `Reader` o como `Writer`, y el compilador rechaza que se escriba en la primera.

**El número de una casilla cuenta el borde.** Alrededor del mapa hay una franja de muros tan ancha como el alcance del sensor, y así ninguna ventana se sale del array. Los mapas de un lote comparten la numeración: los pequeños se completan con muros.

### Copias

`snapshot` escribe un almacén como una lista de números, con cada casilla en fila y columna para que valga en un lote con otros mapas. Delante van dos huellas: la de lo que sigue y la de su origen, que son las reglas, el mapa, las semillas y el número de almacén.

`restore` no se fía de la copia, porque puede venir de un archivo que alguien ha tocado. Comprueba las dos huellas y después lo que dice: que cada índice existe, que nadie comparte casilla, que las estanterías están en su sitio o con su robot, y que los totales, la energía y los pedidos cuadran con el reloj. Si algo falla, el almacén se queda como estaba. Lo que acepta se puede jugar hasta el final.

## El azar por contador

Un sorteo es una función, no un estado que avanza. El generador es Philox4x64-10, de [Salmon y otros](https://www.thesalmons.org/john/random123/papers/random123sc11.pdf): recibe una clave y un contador, y devuelve bits que no guardan relación con los de al lado.

```text
clave     semilla, y una constante de SwarmOps
contador  paso, episodio, número de almacén, y para qué es junto al índice
```

| Para qué | Número | Índice | Semilla |
|---|---|---|---|
| Casilla inicial de cada robot | 0 | robot | `seed` |
| Orientación inicial | 1 | robot | `seed` |
| Qué estantería se pide, en circuito cerrado | 2 | lugar en la secuencia | `demand_seed` |
| Cuántos pedidos llegan, en circuito abierto | 3 | 0 | `demand_seed` |
| Qué estantería pide cada uno | 4 | orden de llegada | `demand_seed` |
| Empates | 5 | 0 | `seed` |
| Averías | 6 | robot | `seed` |
| Casillas que el sensor no ve | 7 | robot y casilla de su ventana | `seed` |
| Seña que enseña cada robot | 8 | robot | `seed` |
| Acción que sortea una política | 9 | robot | `seed` |

De ahí salen tres cosas:

- **El orden da igual.** Un almacén juega lo mismo solo, en un lote, en otra posición del lote y con cualquier número de hilos.
- **Dos formas de controlar los robots reciben los mismos pedidos.** En circuito abierto dependen del paso y no de los robots. En circuito cerrado salen de una secuencia que tampoco depende de cuándo hacen falta. De ella solo se salta la estantería que ya está pedida o que lleva un robot, y en eso sí pueden diferir.
- **Encender algo no altera lo demás.** Si se activan las averías, los pedidos siguen siendo los mismos.

Quien necesite un sorteo nuevo le da un número nuevo en `Use`. Cambiar uno de los que hay cambia todos los episodios guardados.

NumPy trae el mismo generador, y la referencia usa el suyo: los números del motor tienen un árbitro que no comparte código con él.

## Los hilos

`Batch.threads` reparte los almacenes en tramos iguales. Un almacén lo juega entero un solo hilo, que escribe en su fila de cada array, así que no hay nada que proteger y el resultado no depende de cuántos haya. Despertarlos cuesta: con dos almacenes, dos hilos tardan más que uno. Cuánto se gana con muchos está sin medir, por lo mismo que [la velocidad](#frente-a-rware).

Durante un paso, el motor suelta el cerrojo global de Python y los demás hilos del programa siguen. Si uno de ellos llama al mismo simulador, recibe un error en vez de esperar, porque lo que encontraría después no es lo que espera. Leer `simulator.state` no pasa por esa puerta: hacerlo desde otro hilo durante un paso es cosa de quien llama.

Los hilos no pasan a un proceso hijo creado con `fork`. Un simulador que tenga más de uno se quedaría allí esperándolos para siempre, así que cada proceso construye el suyo.

## Cuánto cuesta un paso

Se cuentan instrucciones y no segundos. El número no depende de la frecuencia del procesador ni de lo que haga a la vez, y se puede comparar entre dos versiones. Instrucciones de un paso, con un hilo y un solo almacén por llamada. «Solo jugar» no escribe nada para quien llama; las otras dos columnas incluyen también la máscara, los sucesos, la recompensa y la espera.

<!-- instructions -->
| Casillas | Robots | Alcance del sensor | Solo jugar | Con la ventana | Con el vector de RWARE |
| --- | --- | --- | --- | --- | --- |
| 11×10 | 2 | 1 | 1 271 | 1 704 | 2 039 |
| 11×10 | 4 | 1 | 1 693 | 2 422 | 3 109 |
| 20×10 | 4 | 1 | 1 688 | 2 418 | 3 105 |
| 20×16 | 8 | 1 | 2 477 | 3 796 | 5 187 |
| 29×16 | 16 | 1 | 3 925 | 6 418 | 9 217 |
| 56×34 | 64 | 1 | 12 473 | 22 053 | 33 298 |
| 56×34 | 64 | 5 | 12 473 | 34 597 | 166 418 |

Media de 2 000 pasos en el commit `8dcb62b`, compilado con GNU 15.2.0. Contado con valgrind-3.26.0.
<!-- end of instructions -->

Lo que más cuesta es escribir lo que ve cada robot, y crece con el cuadrado del alcance del sensor: en la última fila, con el vector de RWARE, es casi todo. En el almacén de 20×16 con 8 robots y con la ventana, el paso se reparte así:

<!-- profile -->
| Parte del paso | Instrucciones |
| --- | --- |
| Escribir lo que ve cada robot | 32,7 % |
| Ver quién obedece, mover, girar y levantar | 26,7 % |
| Repartir los almacenes y buscar la memoria de cada uno | 16,0 % |
| Decidir quién entra en cada casilla | 14,9 % |
| Sumar los totales de cada robot | 3,9 % |
| Escribir sucesos y recompensa | 3,6 % |
| Entregar y pedir la siguiente estantería | 2,1 % |
<!-- end of profile -->

Repartir se paga en parte por llamada y no por almacén, así que en un lote grande pesa menos.

La orden que lo mide es `uv run python benchmarks/engine/instructions.py`, y necesita Valgrind.

### Frente a RWARE

<!-- speed -->
**Pendiente.** El equipo en el que se ha hecho esto tiene el procesador limitado por temperatura, y un tiempo medido así no dice nada de otro. Cuando no lo esté: `uv run python benchmarks/engine/against_rware.py`.
<!-- end of speed -->

## Cómo se sabe que está bien

| Qué se comprueba | Dónde | Orden |
|---|---|---|
| Lo mismo que RWARE 2.0.0 en cada paso de episodios completos, con los empates y los pedidos impuestos | `tests/simulators/test_rware.py` | `make test` |
| Lo mismo que la referencia, también en lo que RWARE no tiene | `tests/engine/test_against_reference.py` | `make test` |
| Nadie comparte casilla ni se cruza, y las cuentas cuadran | `tests/contracts/test_simulators.py` | `make test` |
| Una copia cortada, cambiada o de otro almacén se rechaza | `tests/simulators/test_copies.py`, `cpp/engine/tests/copies.cpp` | `make test`, `make native` |
| El mismo resultado con GCC y Clang, sin optimizar, con instrucciones más nuevas y de 1 a 4 hilos | `cpp/engine/tests/golden.cpp` | `make native` |
| Ni accesos fuera de rango, ni aritmética sin definir, ni carreras entre hilos | Los sanitizers, sobre las pruebas de C++ y las de Python | `make native`, `make sanitized` |
| Con mapas, reglas, acciones y copias al azar tampoco | `cpp/engine/tests/fuzz_play.cpp` y `fuzz_copies.cpp` | `make fuzz` |
| Que las pruebas ven los fallos | `tests/engine/mutants.py`, que mete seis en el motor, de uno en uno | `make mutants` |

## Para cambiarlo

- **Una regla** se cambia primero en la referencia, con su prueba, y después en el motor. Si con las mismas entradas sale otro episodio, sube `RULES_VERSION` en los dos sitios y `golden.cpp` pide sus valores nuevos.
- **Una función que se llama desde Python** cambia los tipos: `make stubs` los escribe.
- **Otro procesador.** El módulo sirve para cualquier x86-64. Para usar instrucciones más nuevas, `SKBUILD_CMAKE_DEFINE=SWARMOPS_MARCH=x86-64-v3 uv sync --reinstall-package swarmops`. Los resultados son los mismos, y `golden.cpp` lo comprueba también con esa opción.

Por qué la interfaz es así está en [la decisión 0002](decisiones/0002-interfaz-por-lotes.md), y por qué el azar y los hilos, en [la 0003](decisiones/0003-azar-por-contador-e-hilos.md).
