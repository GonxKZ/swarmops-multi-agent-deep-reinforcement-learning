# El simulador desde Gymnasium y PettingZoo

Quien ya tenga sus algoritmos puede usar los almacenes de SwarmOps sin aprender sus contratos. Hay dos vistas del mismo simulador:

- `WarehouseVectorEnv` es un [`VectorEnv` de Gymnasium](https://gymnasium.farama.org/api/vector/): muchos almacenes a la vez, y en cada uno decide todo el equipo.
- `WarehouseParallelEnv` es un [`ParallelEnv` de PettingZoo](https://pettingzoo.farama.org/api/parallel/): un almacén, y cada robot es un agente.

Con la misma semilla y las mismas acciones, las dos juegan la misma partida que el simulador. Necesitan el extra `envs`, que `make setup` ya instala:

```sh
uv sync --locked --extra envs
```

## Muchos almacenes a la vez

```python
import numpy as np

from swarmops.maps.catalogue import load_suite
from swarmops.views.vector import WarehouseVectorEnv

envs = WarehouseVectorEnv(load_suite("demo"), num_envs=3)
random = np.random.default_rng(0)
seen, info = envs.reset(seed=0)
print({name: array.shape for name, array in seen.items()})

delivered, over = np.zeros(3), np.zeros(3, bool)
while not over.any():
    scores = random.random(info["action_mask"].shape) * info["action_mask"]  # al azar, entre las que hacen algo
    seen, reward, _, over, info = envs.step(scores.argmax(axis=-1))
    delivered += reward
print("entregas:", delivered)

seen, info = envs.reset(options={"reset_mask": over})  # empieza la partida siguiente
```

```text
{'window': (3, 2, 3, 3), 'body': (3, 2, 4), 'marks': (3, 2, 3, 3), 'route': (3, 2, 13)}
entregas: [0. 0. 0.]
```

Moviéndose al azar no se entrega casi nada, que es lo normal en este problema.

**La observación no es una copia.** Es la memoria donde escribe el simulador, y cambia en la llamada siguiente. Quien la guarde tiene que copiarla.

## Un agente por robot

```python
from swarmops.maps.catalogue import load_suite
from swarmops.views.parallel import WarehouseParallelEnv

env = WarehouseParallelEnv(load_suite("demo"), scenario=1)
seen, info = env.reset(seed=0)
for number, robot in enumerate(env.agents):
    env.action_space(robot).seed(number)

delivered = dict.fromkeys(env.agents, 0)
while env.agents:
    actions = {robot: env.action_space(robot).sample(info[robot]["action_mask"]) for robot in env.agents}
    seen, reward, _, _, info = env.step(actions)
    for robot in reward:
        delivered[robot] += reward[robot]
print("entregas:", delivered)
print("estado:", env.state().shape)
```

```text
entregas: {'robot_0': 1.0, 'robot_1': 0.0}
estado: (36,)
```

Aquí todo son copias. `state()` da lo que cambia en el almacén entero, para un crítico que lo vea todo al entrenar:

- seis números por robot: fila, columna, orientación, estantería que lleva o −1, energía y pasos que le quedan ocupado;
- y tres por estantería: fila, columna y cuántos pasos lleva esperando su pedido más antiguo, o −1 si nadie la ha pedido. Si otro plano del conjunto tiene más estanterías, las que aquí faltan son tres veces −1: así todas las partidas de un conjunto tienen los mismos espacios.

## Qué ve cada robot

| Nombre | Tamaño por robot | Qué es |
|---|---|---|
| `window` | 3×3 | Los códigos de las casillas que tiene alrededor, con el norte arriba. Cada bit es una marca de `Cell`, en `contracts/grid.py` |
| `body` | 4 | Orientación, si va cargado, energía de 0 a 255 y pasos que le quedan ocupado |
| `marks` | 3×3 | La seña de cada robot que ve: un número de 1 a 255 que cambia con la partida |
| `route` | 4 + 3×3 | Qué le toca hacer, dónde, cuánto le falta y cuánto más cerca de la meta está cada casilla de su ventana |
| `position` | 2 | Fila y columna. Solo si se pide |

La ventana mide lo que diga `sensor_range` en las reglas del conjunto. Cuánto sabe el robot se elige con `spec=ObservationSpec(...)`, de `swarmops.contracts.control`: `level=1` quita `route`, y `level=3` o `coordinates="absolute"` añaden `position`. [formulacion.md](formulacion.md#qué-sabe-quien-decide) cuenta qué significa cada nivel.

`info["action_mask"]` marca con un 1 las acciones que harían algo si nadie se cruza. Las otras se pueden elegir, pero el robot se queda como está. Esperar está siempre entre las primeras, salvo que las reglas cobren energía por ello y no quede.

## Lo que conviene saber antes de entrenar

- **La recompensa son los pedidos entregados**: los de todo el equipo en la primera vista, que da además los de cada robot en `info["robot_reward"]`, y los de cada uno en la segunda. Quien quiera otra señal tiene que calcularla.
- **La partida se corta, no se acaba.** A los 500 pasos sale `truncated`, y `terminated` no sale nunca. [Por qué importa](formulacion.md#el-corte-no-es-un-final).
- **Nada vuelve a empezar solo.** `VectorEnv` lleva `AutoresetMode.DISABLED`: después del corte todavía se puede mirar la última observación, y es quien entrena el que llama a `reset` con los almacenes que han terminado.
- **Sin semilla, `reset` empieza la partida siguiente** de cada almacén, y la primera vez, la del conjunto. Con una, vuelve a la primera, con esa semilla en el lugar de las dos que lleva el conjunto.
- **Un conjunto de prueba no se abre** si no se escribe `final=True`: quien lo hace dice que ya no va a decidir nada con el resultado.
- **Se puede cambiar el simulador y el reparto de pedidos**, por ejemplo con `simulator=Component(name="ghost")`, de `swarmops.contracts.config`. `swarmops components` dice cuáles hay. `reference` es lento: vale para probar, no para entrenar en serio.
