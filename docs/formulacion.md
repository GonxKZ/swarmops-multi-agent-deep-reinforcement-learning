# El problema, escrito con precisión

En un almacén hay estanterías que los robots pueden levantar, estaciones donde una persona recoge lo que hay en ellas y pasillos estrechos. Cada pedido pide una estantería. Un robot va a buscarla, la lleva a una estación y la deja en un hueco libre. Lo difícil es que todos comparten los pasillos.

El punto de partida es [RWARE](https://github.com/semitable/robotic-warehouse), el almacén con el que [Papoudakis y otros](https://arxiv.org/abs/2006.07869) compararon algoritmos de aprendizaje entre varios agentes. Un **episodio** dura 500 pasos si no se dice otra cosa, y en cada **paso** cada robot elige una acción.

## Las piezas

Es un Dec-POMDP: un proceso de decisión en el que un equipo comparte la recompensa, pero cada miembro decide solo con lo que él ha visto ([Amato](https://arxiv.org/abs/2405.06161) lo explica desde el principio). Se define con ⟨I, S, {Aᵢ}, T, R, {Ωᵢ}, O, H, γ⟩.

| Pieza | Qué es aquí | Dónde está |
|---|---|---|
| I | Entre 1 y 255 robots iguales | `Rules.robots` |
| S | El mapa; la casilla, la orientación, la carga, la energía y la ocupación de cada robot; la casilla de cada estantería; los pedidos y su antigüedad; y el número de almacén, de episodio y de paso, que fijan todo el azar que queda | `StateView`, `Simulator.snapshot` |
| Aᵢ | Esperar, avanzar, girar a la izquierda o a la derecha, y levantar o dejar la estantería | `Action` |
| T | Las ocho fases de [un paso](#un-paso-en-orden) | `Simulator.step` |
| R | Los pedidos que entrega el equipo en el paso | La suma de `StepArrays.reward` |
| Ωᵢ, O | Uno de los cuatro niveles de [lo que sabe quien decide](#qué-sabe-quien-decide). Que falle un sensor es parte de O | `Observation`, `Rules.sensor_dropout` |
| H, γ | El almacén no termina nunca: los 500 pasos son un corte. γ = 0,99 | `StepArrays.truncated` |

[Bernstein y otros](https://arxiv.org/abs/1301.3836) demostraron que un problema así, con un número fijo de pasos, no se puede resolver de forma exacta en tiempo polinómico aunque haya pocos agentes. Por eso no hay un óptimo con el que compararse. En su lugar, la comparación será con planificadores que lo ven todo, y con esos mismos en un almacén donde los robots se atraviesan (`ghost`): la diferencia entre los dos es lo que cuesta estorbarse.

## Un paso, en orden

El orden de las fases es parte de las reglas. Cambiarlo da otro episodio.

1. **Leer las acciones.** Una acción que no existe se marca y cuenta como esperar. Un robot ocupado gasta uno de sus pasos y no obedece. Aquí se sortean las averías. Quien no tiene energía para la acción no la hace. Quien avanza contra un muro, o cargado contra una estantería apoyada, se queda donde está.
2. **Resolver los conflictos** entre los que quieren avanzar.
3. **Mover a todos a la vez.** Primero dejan su casilla y después ocupan la nueva.
4. **Girar, levantar y dejar.** Una estantería solo se deja en una casilla de almacenamiento vacía.
5. **Pagar y cargar energía.** Se paga lo que se ha hecho, no lo que se ha pedido.
6. **Entregar.** Un robot que está en una estación con una estantería pedida entrega el pedido más antiguo de esa estantería. En circuito cerrado se abre a cambio el siguiente pedido de la secuencia.
7. **Recibir pedidos**, solo en circuito abierto.
8. **Avanzar el reloj.**

En **circuito cerrado** hay siempre el mismo número de pedidos abiertos; en **circuito abierto** llegan solos, a un ritmo que no depende de los robots.

### Conflictos

| Qué pasa | Cómo acaba | Suceso de quien se queda |
|---|---|---|
| Varios quieren la misma casilla libre | Entra quien lleva detrás la fila más larga. Si empatan, se sortea; `Rules.tie` permite decidirlo de otra forma | `LOST_RACE` |
| Dos quieren cambiarse el sitio | Ninguno se mueve | `SWAP` |
| Uno quiere la casilla que otro deja | Entra | |
| Tres o más quieren moverse en círculo | Se mueven todos | |
| La casilla la ocupa alguien que no intenta salir, o al que para un muro o una estantería | Espera | `QUEUED` |
| La ocupa alguien que quería salir y no ha podido por otro robot | Espera | `DRAGGED` |

Dos robots nunca están en la misma casilla ni se cruzan: **no hay choques que contar**, y las pruebas lo comprueban en cada paso. Lo que se mide es cuántos avances se anulan y por qué. Con `Rules.following` apagado, nadie entra en una casilla en el mismo paso en que otro la deja: quien va detrás recibe `QUEUED`, también si el de delante sale.

### Lo que no tiene RWARE

La energía y los cargadores, el tiempo que se tarda en levantar una estantería o en servir un pedido, las averías, los sensores que fallan, los pedidos que llegan solos y la prohibición de seguir de cerca. Todo está apagado si nadie lo pide. **Los costes de energía son números puestos a mano**: no se han medido en ningún robot.

Con lo demás igual, hay tres diferencias:

- **Los empates.** RWARE los resuelve según el orden en que recorre un conjunto de Python, que depende de las coordenadas. Aquí se sortean, para que ningún lugar del mapa tenga ventaja.
- **Las estanterías en el aire.** RWARE puede pedir una que ya lleva otro robot. Aquí no, salvo con `Rules.reissue_lifted`.
- **El corte de los 500 pasos.** RWARE 2.0.0 devuelve `done=True, truncated=False`, como si el almacén se acabara. Aquí es un corte, y [más abajo](#el-corte-no-es-un-final) se cuenta por qué importa.

`tests/simulators/test_rware.py` juega los mismos episodios en RWARE 2.0.0 y en este simulador, y compara cada paso.

## Qué sabe quien decide

Lo que sabe cada robot es un factor de los experimentos, no un detalle de cada método.

| Nivel | Qué recibe |
|---|---|
| 1, local | Una ventana de 3×3 casillas alrededor de él (el tamaño se puede cambiar), su orientación, si va cargado, su energía, los pasos que le quedan ocupado, la seña de los robots que ve y qué acciones harían algo si nadie se cruza |
| 2, objetivo | Además, qué le toca hacer, dónde, cuánto le falta y cuánto más cerca de la meta está cada casilla de su ventana. Eso sale del plano, así que lo sabe también donde el sensor falla. Las estanterías que le cierran el paso cuando va cargado solo se le marcan donde las ve |
| 3, mensajes | Además, lo que envían los robots cercanos, con un paso de retraso |
| 4, global | Todo. Es lo que usa un planificador |

Qué acciones harían algo (`Observation.allowed`) no depende del sensor: es lo que el robot nota al tocar lo que tiene delante o debajo. Uno cargado sabe así que hay una estantería en la casilla de delante aunque el sensor le haya fallado justo ahí. De los demás robots no le dice nada.

El objetivo lo pone el mismo reparto que usan los planificadores, como lo daría el sistema de gestión de un almacén. `observer.py` arma hoy los niveles 1 y 2, y la posición con la que el 3 sabrá quién está cerca; los mensajes llegarán con las redes que los escriban.

Una política local decide con su propia historia de observaciones y acciones. En el **entrenamiento independiente**, el crítico (la red que estima cuánto vale una situación) también ve solo eso. En el **entrenamiento centralizado con ejecución descentralizada**, conocido como CTDE por sus siglas en inglés, el crítico ve el estado entero mientras se entrena, y la política no lo ve nunca.

Que una política no hace trampa no depende de la buena voluntad de quien la escriba. Solo recibe un `Observation`, que no lleva a ningún sitio desde el que se pueda preguntar al simulador, y `tests/observer/test_observer.py` cambia todo lo que un robot no ve, también donde le ha fallado el sensor, y exige que en los niveles 1 y 2 siga recibiendo lo mismo.

### La seña

Es un número de 1 a 255 que cada robot recibe al empezar el episodio y que ven sus vecinos. No hay dos iguales en un almacén, y cambian con el episodio.

Hace falta porque dos robots con la misma red y la misma vista hacen siempre lo mismo. Si se encuentran de frente, los dos esperan o los dos avanzan, y sin algo que los distinga no hay forma de que uno ceda el paso. Con el número fijo de cada robot también se distinguirían, pero entonces la red podría aprenderse un papel para cada uno.

## Recompensa

La que se publica es siempre la misma: pedidos entregados por el equipo.

La señal con la que se entrena puede ser otra, porque entregar un pedido son decenas de acciones seguidas y con esa única señal se tarda mucho en aprender. Será esta, con las partes guardadas por separado:

```
r_i = d_i + κ·F_i

d_i   entregas: las del propio robot o la suma de las del equipo
F_i = γ·Φ_i(s') − Φ_i(s),   Φ_i(s) = −resto_i(s) / L

resto_i   acciones que le faltan al robot i para acabar lo que lleva entre manos si nadie le estorba
L         lo que cuesta de media, en ese mapa, ir de una estación a una estantería y volver
```

`resto_i` ya existe: es `Goals.remaining` y lo escribe el reparto. El cálculo de la recompensa llegará con el entrenamiento, y hay tres detalles que se estropean con facilidad:

- **El salto de Φ al recibir otro pedido cuenta.** Quitarlo cambia lo que se está premiando.
- **En un corte, Φ no se pone a cero.** El episodio no ha terminado.
- **La recompensa de equipo es la suma, no la media.** Al entregar, al robot le toca devolver la estantería, que es más o menos medio viaje, así que su potencial cae cerca de 0,5. Con la suma, entregar sigue saliendo a cuenta: 1 − 0,5. Con la media de doce robots, no: 1/12 − 0,5.

El potencial usa información que una política de nivel 1 no tiene. Se puede, porque la recompensa no se usa al ejecutar, pero hay que decirlo al publicar el resultado.

## El corte no es un final

Al cumplirse los 500 pasos, el almacén sigue ahí. Quien aprenda tiene que seguir contando el valor del estado siguiente, y por eso el simulador solo da `truncated` y nunca dice que algo haya terminado.

Hay una forma de comprobarlo. Con recompensa 1 en cada paso y γ = 0,99, el valor tiende a 1 / (1 − 0,99) = 100. Si sale bastante menos, el corte se está tratando como un final.

## Qué queda fuera

La física continua (aceleración, giros que duran varios pasos), los robots de tipos distintos, la conexión con robots reales y el entrenamiento en varias máquinas. Ninguna de las preguntas del proyecto lo necesita:

1. ¿Qué mejora más el resultado: decirle a cada robot adónde va, o cambiar de algoritmo?
2. Con la misma red y el mismo ajuste, ¿sirve de algo que el crítico vea todo el almacén mientras se entrena?
3. En almacenes que no ha visto, ¿se acerca una política aprendida a un buen planificador?
4. ¿Cuánto mejora esa política si una capa sin aprendizaje resuelve los cruces detrás de ella?
