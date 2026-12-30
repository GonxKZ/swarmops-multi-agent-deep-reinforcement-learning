# Cómo aprenden los robots

Hay cinco algoritmos: `ippo`, `mappo`, `idqn`, `vdn` y `qmix`. Los cinco entrenan la misma red, la que mueve a cada robot, y se diferencian en cómo saben si una acción fue buena. Aquí se cuenta qué lee esa red, qué calcula cada algoritmo, en qué se aparta de los artículos y cómo se ha comprobado. Por qué están escritos aquí y no salen de una biblioteca está en la [decisión 0007](decisiones/0007-algoritmos-propios-y-varias-semillas.md).

| Nombre | Cómo decide un robot | Con qué se le corrige mientras aprende |
|---|---|---|
| `ippo` | Sortea con las probabilidades que da su red | Un crítico que ve lo mismo que él |
| `mappo` | Igual | Un crítico que ve todo el almacén |
| `idqn` | Casi siempre hace lo que más vale según su red | Lo que cobra él |
| `vdn` | Igual | Lo que cobra el equipo, como suma de lo que vale cada robot |
| `qmix` | Igual | Lo que cobra el equipo, combinado por otra red que ve todo el almacén |

El almacén entero solo se mira al entrenar. La red que mueve a los robots no lo recibe nunca, y una prueba lo cambia para comprobar que ninguna puntuación se mueve.

## La red de cada robot

Tiene dos capas de 128 números con ReLU y una salida por acción. Con `sharing = "all"`, que es lo normal, todos los robots usan los mismos pesos y valen para cualquier número de ellos. Con `sharing = "none"`, cada robot tiene los suyos. Compartirlos dio más recompensa a [Papoudakis y otros](https://arxiv.org/abs/2006.07869) en todos los entornos que probaron, RWARE incluido, menos en los juegos de matrices.

| Red | Números que lee | Pesos |
|---|---|---|
| Nivel 1 | 146 | 35.973 |
| Nivel 2 | 172 | 39.301 |
| Nivel 2, con memoria de 128 | 172 | 121.861 |
| Nivel 3, mensajes aprendidos | 172 y los mensajes | 49.073 |
| Nivel 3, mensajes escritos a mano | 172 y los mensajes | 48.041 |

**Qué lee.** Lo que trae `Observation`, visto desde el robot. La ventana se gira hasta que lo que tiene delante queda arriba, y así un pasillo es igual vaya en la dirección que vaya. De cada casilla recibe un bit por cada cosa que puede haber, hacia dónde mira el robot que la ocupe, su seña y si es mayor que la propia. De sí mismo, la orientación, la carga, la energía, los pasos que seguirá ocupado, las acciones útiles y los ocho bits de su seña. Desde el nivel 2, también la tarea, dónde está la meta, lo que falta y cuánto acerca cada casilla. Todo queda en números de tamaño parecido, porque la primera capa se fijaría solo en los más grandes.

**Qué devuelve.** Una puntuación por acción. Las que no harían nada reciben menos infinito y no salen nunca, ni al sortear ni al elegir la mejor. Esperar siempre se puede.

**La misma política juega igual en otro equipo.** Repartir una cuenta entre más hilos, o hacerla en otro procesador, cambia los últimos decimales. Por eso `NetworkPolicy` calcula en la CPU con números de 64 bits y, en cada paso, redondea a una millonésima las puntuaciones y lo que recuerda el robot: lo que cambia se pierde ahí. Al aprender se usan números de 32 bits, que ocupan la mitad.

**Memoria** (`memory = 128`). Una [GRU](https://arxiv.org/abs/1406.1078) sustituye a la segunda capa. Se borra al empezar un episodio y el gradiente retrocede 20 pasos como mucho (`span`). La política y el crítico tienen cada uno la suya: con una sola para los dos, [Ni y otros](https://arxiv.org/abs/2110.05038) no consiguieron aprender ninguna de las dos tareas en las que lo probaron.

**Mensajes** (nivel 3). En cada paso un robot dice ocho bits, y en el siguiente los oyen los que están a cinco casillas o menos, contadas por filas y columnas. Son 8 bits por robot y paso, los oiga quien los oiga. Quien escucha los junta con atención: cuatro cabezas comparan lo que buscan con los bits de cada mensaje y suman los que encajan. También pueden no hacer caso de ninguno. Hay dos clases:

- **Aprendidos** (`messages = "learned"`). El mensaje sale de lo que ve quien habla, sin lo que ha oído, así que una noticia no pasa de un robot a otro.
- **Escritos a mano** (`messages = "written"`). Tres bits con la tarea, uno con la carga y cuatro con el lado por el que quiere salir de su casilla. Sirven para saber si los aprendidos aportan algo más que lo evidente.

Para averiguar si una política ya entrenada usa lo que oye, `Channel` estropea los mensajes sin volver a entrenarla: los pone a cero (`silent`), hace que cada robot emita el de otro (`shuffled`) o pierde una parte (`lost`).

## `ippo` y `mappo`

Son la misma clase, `PPO`. [PPO](https://arxiv.org/abs/1707.06347) juega un tramo con la política que tiene, calcula cuánto mejor de lo esperado fue cada acción y sube la probabilidad de las buenas, pero sin alejarse mucho de lo que hacía al recoger los datos.

```
δ_t = r_t + γ·(1 − fin_t)·V_{t+1} − V_t
A_t = δ_t + γ·λ·(1 − fin_t)·(1 − corte_t)·A_{t+1}

ρ   = π(a|h) / π_ant(a|h)
L   = −media[ min(ρ·A, recorta(ρ, 1−ε, 1+ε)·A) ] − c·entropía + v·media[ (V − retorno normalizado)² ]

r       lo que cobra el robot en el paso t
V       lo que el crítico espera que cobre a partir de ahí; V_{t+1} se calcula con lo último que vio el robot
A       la ventaja: cuánto mejor fue de lo esperado, mirando cada vez menos los pasos siguientes (λ = 0,95)
ρ       cuánto ha cambiado la probabilidad de la acción desde que se eligió
ε       cuánto se deja cambiar en una actualización, 0,2
c, v    lo que pesa no decidirse demasiado pronto, 0,01, y lo que pesa el error del crítico, 0,5
```

La ventaja es la de [Schulman y otros](https://arxiv.org/abs/1506.02438). `fin` y `corte` dicen qué hacer donde acaba un episodio. Los de aquí se paran a los 500 pasos y el almacén sigue, así que es un corte: lo que venía después todavía vale, como piden [Pardo y otros](https://arxiv.org/abs/1712.00378), pero no se sigue sumando con los pasos del episodio siguiente.

La diferencia entre los dos está en `Critic`:

- En **`ippo`** ([de Witt y otros](https://arxiv.org/abs/2011.09533)) lee lo que ve el robot, a través de la misma clase de red.
- En **`mappo`** ([Yu y otros](https://arxiv.org/abs/2103.01955)) lee además `Inputs.central`, los números de cada robot que solo se dan al entrenar, y junto a cada robot pone la media de lo que ha entendido de todos. Con la media vale para cualquier número de robots.

El crítico central no recibe solo el estado del almacén: conserva lo que ve cada robot. [Lyu y otros](https://arxiv.org/abs/2201.01221) demostraron que un crítico que solo mira el estado puede sesgar el gradiente de la política, porque distingue situaciones que para el robot son la misma. En el nivel 3, ningún crítico recibe los mensajes.

**En qué se aparta de los artículos**

- De Witt y otros, y Yu y otros, frenan también los cambios del crítico. Aquí no: es una pieza más que ajustar.
- Yu y otros aconsejan no partir los datos. Aquí se pasa por ellos cuatro veces, en cuatro trozos de almacenes enteros, que es como aprendió el prototipo. Las dos cosas son opciones: `epochs` y `minibatches`.
- El crítico aprende retornos normalizados, como el de Yu y otros. Su [código](https://github.com/marlbenchmark/on-policy) olvida poco a poco lo antiguo y el de aquí no, pero lo hace tan despacio (0,99999 en cada actualización) que después de mil al primer retorno le queda el 99 % de su peso.
- Yu y otros usan un error que deja de crecer al cuadrado cuando es grande; aquí es siempre el cuadrado.
- De Witt y otros dan a cada robot los últimos cuadros que ha visto. Aquí ve solo el actual, y para recordar está la memoria.

## `idqn`, `vdn` y `qmix`

También son una sola clase, `QLearning`. La red ya no da probabilidades: cada puntuación es Q, lo que el robot espera cobrar si hace esa acción y después sigue como sabe. Aprende de jugadas antiguas, que el bucle de entrenamiento guarda y le vuelve a dar.

```
a*   = argmax_a Q(h', a; θ)                         la red que aprende elige
y    = r + γ·(1 − fin)·Q_eq(s', a*; θ⁻)             y la copia lenta valora
L    = media[ (y − Q_eq(s, a; θ))² ]
θ⁻  ← θ⁻ + 0,01·(θ − θ⁻)                            después de cada actualización

idqn   Q_eq = Q_i, y r es lo que cobra el robot i
vdn    Q_eq = Σ_i Q_i
qmix   Q_eq = |w2|·ELU(Σ_i |w1_i|·Q_i + b1) + v     w1, w2, b1 y v los escribe otra red que ve el almacén
```

Que una red elija y otra valore es la Q doble de [van Hasselt y otros](https://arxiv.org/abs/1509.06461): una sola escogería siempre la acción que más ha sobrestimado.

- **`idqn`** ([Tampuu y otros](https://arxiv.org/abs/1511.08779)): cada robot aprende como si los demás fueran parte del almacén.
- **`vdn`** ([Sunehag y otros](https://arxiv.org/abs/1706.05296)): lo que vale el equipo es la suma. Cada robot aprende qué parte de lo que cobra el equipo le corresponde.
- **`qmix`** ([Rashid y otros](https://arxiv.org/abs/1803.11485)): lo que vale el equipo puede depender de la situación, pero nunca baja cuando sube lo que vale un robot. De eso se encargan los valores absolutos. Así, si cada robot elige lo mejor para él, el equipo también elige lo mejor.

`vdn` y `qmix` aprenden de la **media** de lo que cobran los robots, no de la suma. La recompensa de cada uno ya lleva sus entregas y lo que se ha acercado a su meta, y la media las trata igual. También hace que los números no crezcan con el número de robots.

**Exploración.** Al principio los robots prueban cualquier acción útil. La parte de las veces que hacen algo distinto de lo mejor baja en línea recta hasta el 5 % (`exploration`) cuando ha pasado la mitad del entrenamiento (`exploration_decay`).

**La política que queda** es esa exploración final: la mejor acción el 95 % de las veces y las demás útiles a partes iguales. Es lo que devuelve `NetworkPolicy`, y no la mejor acción siempre, porque dos robots que se cierran el paso y siempre hacen lo mismo no salen nunca de ahí.

**En qué se aparta de los artículos**

- La red que mezcla en `qmix` escribía una columna de pesos por cada número de robot, y solo servía para esa cantidad. Aquí los pesos de un robot salen de lo que él ve y de la media de todos, y vale para cualquiera.
- La copia lenta sigue a la otra poco a poco. Van Hasselt y otros, y Rashid y otros, la copian entera cada cierto tiempo.
- [Foerster y otros](https://arxiv.org/abs/1702.08887) avisan de que las jugadas antiguas confunden a quien aprende por su cuenta, porque los demás robots ya no actúan igual, y proponen añadir a lo que ve cada robot en qué momento del entrenamiento se jugaron. Aquí no se hace. Es una desventaja conocida de `idqn`.
- Las jugadas antiguas vuelven con la memoria que tenía el robot en el primer paso. [Hausknecht y Stone](https://arxiv.org/abs/1507.06527) la ponen a cero o repasan el episodio entero.

## Mensajes que se pueden aprender

Un bit no tiene pendiente, así que no hay gradiente que llegue a quien habló. En [DIAL](https://arxiv.org/abs/1605.06676) se envían números con ruido al entrenar y bits al ejecutar. Aquí se envían bits siempre, y en el camino de vuelta el gradiente pasa como si fueran una tangente hiperbólica, que es una variante de lo que [Bengio y otros](https://arxiv.org/abs/1308.3432) llaman *straight-through*. Se hace así por PPO: necesita volver a calcular la probabilidad exacta con la que se eligió cada acción, y con ruido en los mensajes no podría.

La atención viene de [TarMAC](https://arxiv.org/abs/1810.11187), donde cada robot envía, además de lo que dice, una firma para que le encuentren. Aquí los bits hacen de las dos cosas y no se envía nada más.

## Qué cuenta cada actualización

`learn` devuelve estas cifras, una por semilla:

| Cifra | Quién la da | Qué dice |
|---|---|---|
| `value` | Todos | Lo que se espera cobrar, de media |
| `gradient` | Todos | Cuánto mide el gradiente antes de recortarlo |
| `return` | `ippo` y `mappo` | A lo que apunta el crítico |
| `explained_variance` | `ippo` y `mappo` | 1, el crítico acierta cada retorno; 0, no sabe más que su media. No baja de −1 |
| `entropy` | `ippo` y `mappo` | Lo indecisa que está la política. Si se acerca a 0 muy pronto, ha dejado de probar |
| `divergence` y `clipped` | `ippo` y `mappo` | Cuánto se ha alejado la política de la que jugó, y qué parte de las acciones ha llegado al tope de `clip` |
| `policy_loss` y `value_loss` | `ippo` y `mappo` | El primer sumando de L y el último, este sin multiplicar por v |
| `loss` y `target` | `idqn`, `vdn` y `qmix` | L y la media de y |

## Cómo se sabe que están bien

Una curva que sube no demuestra nada: un algoritmo con un error también puede aprender algo. Estas pruebas van en `tests/learning/` y `tests/contracts/test_learners.py`, y el CI las pasa en cada cambio.

- **A mano.** La ventaja, el objetivo de Q, la normalización y el recorte, con un corte y un final dentro.
- **Contra [TorchRL](https://github.com/pytorch/rl)**, que solo se instala para esto. La ventaja y los dos mezcladores, con los mismos pesos, coinciden hasta 0,00001.
- **Lo que tiene que cumplirse siempre.** El equipo nunca pierde cuando un robot gana. Una secuencia entera da lo mismo que paso a paso. Una acción inútil no sale. Un almacén, o una semilla, no altera a otro. Reordenar los robots reordena sus puntuaciones. Lo que sabe un robot solo llega a otro en un mensaje. Una política da los mismos bits con otro lote, con otro número de hilos y en otro procesador.
- **Juegos con respuesta conocida:**

| Juego | Qué tiene que pasar |
|---|---|
| Dos pasos, de [Rashid y otros](https://arxiv.org/abs/2003.08839). El primer robot elige la sala en la que siempre se cobra 7 o la que paga 0, 1 u 8 según lo que hagan los dos | `qmix` cobra 8. `idqn` y `vdn` se quedan en 7, porque de media la segunda sala paga menos |
| Recompensa 1 en cada paso, sin fin | El crítico se acerca a 1 / (1 − 0,99) = 100. Si cada corte se toma por un final, se queda cerca de 80 |
| Dos robots de frente y un hueco para uno. Cobran 1 si pasa uno, −0,5 si lo intentan los dos y nada si esperan | Cada uno ve la seña del otro, y los cinco aprenden a cederse el paso. Sin señas verían lo mismo, y la red les daría a los dos las mismas puntuaciones |
| Una señal en el primer paso y una pregunta en el cuarto | Con memoria aciertan. Sin ella no pasan de lanzar una moneda |

Que aprendan a mover robots en un almacén se comprueba con el entrenamiento, no aquí.

## Artículos

| Para qué | Artículo |
|---|---|
| PPO | Schulman y otros, 2017, [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) |
| Ventaja generalizada | Schulman y otros, 2015, [arXiv:1506.02438](https://arxiv.org/abs/1506.02438) |
| PPO independiente | de Witt y otros, 2020, [arXiv:2011.09533](https://arxiv.org/abs/2011.09533) |
| PPO con crítico central | Yu y otros, 2021, [arXiv:2103.01955](https://arxiv.org/abs/2103.01955) |
| Críticos que ven el estado | Lyu y otros, 2022, [arXiv:2201.01221](https://arxiv.org/abs/2201.01221) |
| Cortes por tiempo | Pardo y otros, 2017, [arXiv:1712.00378](https://arxiv.org/abs/1712.00378) |
| Q doble | van Hasselt y otros, 2015, [arXiv:1509.06461](https://arxiv.org/abs/1509.06461) |
| Q independiente | Tampuu y otros, 2015, [arXiv:1511.08779](https://arxiv.org/abs/1511.08779) |
| Jugadas antiguas que confunden | Foerster y otros, 2017, [arXiv:1702.08887](https://arxiv.org/abs/1702.08887) |
| VDN | Sunehag y otros, 2017, [arXiv:1706.05296](https://arxiv.org/abs/1706.05296) |
| QMIX y el juego de dos pasos | Rashid y otros, 2018 y 2020, [arXiv:1803.11485](https://arxiv.org/abs/1803.11485) y [arXiv:2003.08839](https://arxiv.org/abs/2003.08839) |
| GRU | Cho y otros, 2014, [arXiv:1406.1078](https://arxiv.org/abs/1406.1078) |
| Memoria en Q | Hausknecht y Stone, 2015, [arXiv:1507.06527](https://arxiv.org/abs/1507.06527) |
| Memoria en política y crítico | Ni y otros, 2021, [arXiv:2110.05038](https://arxiv.org/abs/2110.05038) |
| Compartir pesos, y estos algoritmos en RWARE | Papoudakis y otros, 2020, [arXiv:2006.07869](https://arxiv.org/abs/2006.07869) |
| Mensajes aprendidos | Foerster y otros, 2016, [arXiv:1605.06676](https://arxiv.org/abs/1605.06676) |
| Atención entre robots | Das y otros, 2018, [arXiv:1810.11187](https://arxiv.org/abs/1810.11187) |
| Gradiente a través de un bit | Bengio y otros, 2013, [arXiv:1308.3432](https://arxiv.org/abs/1308.3432) |
