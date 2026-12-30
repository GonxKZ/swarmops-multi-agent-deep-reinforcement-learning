# Grabar un episodio y verlo

`swarmops replay` guarda un episodio en un archivo, comprueba que al jugarlo otra vez sale el mismo y lo mete en una página que se abre con doble clic. Para ver la página no hace falta instalar nada ni tener red.

## Del episodio a la página

```bash
uv run swarmops replay record --suite demo --output atasco.swarm.json.gz
uv run swarmops replay record --suite demo --simulator ghost --output sin-choques.swarm.json.gz
uv run swarmops replay verify atasco.swarm.json.gz sin-choques.swarm.json.gz
uv run swarmops replay bundle atasco.swarm.json.gz sin-choques.swarm.json.gz --output comparacion.html
```

```text
atasco.swarm.json.gz: 16 deliveries in 500 steps, map demo, warehouse 4000000
sin-choques.swarm.json.gz: 45 deliveries in 500 steps, map demo, warehouse 4000000
atasco.swarm.json.gz: the same episode, with the same 11 digests
sin-choques.swarm.json.gz: the same episode, with the same 11 digests
comparacion.html: open it in a browser
```

Son los mismos pedidos, el mismo mapa y las mismas posiciones de salida. Cambia el simulador: en `reference` los robots se estorban y en `ghost` se atraviesan. `bundle` admite uno o dos episodios; desde la propia página se puede abrir otro.

![Los dos episodios en el paso 300](imagenes/visor-comparar.png)

## Qué se ve

- **El plano.** Un robot vacío es un disco y uno cargado, un cuadrado; la flecha dice hacia dónde mira. La estantería que alguien ha pedido es naranja y tiene un hueco en medio. El significado de cada signo está debajo del plano.
- **La línea de tiempo**, encima del deslizador: una raya por entrega, una cruz por avería y una mancha tan alta como robots llevan diez pasos o más esperando. Pulsar en ella salta a ese paso. En la imagen se ve sin leer nada que el episodio A se para a los 182 pasos y el B no.
- **Un robot de cerca.** Al elegirlo en *Follow*, o al pulsar en él, la página enseña lo que tiene en su ventana, adónde va y por qué no avanza: «waited: it is face to face with a robot that wants its cell».
- **El mapa de esperas.** Cuántos pasos se ha esperado en cada casilla durante todo el episodio. Con dos episodios, un color significa lo mismo en los dos.
- **La tabla**, con lo que ha hecho cada robot en el último paso y sus totales hasta ahí.

Una **espera** es un paso en el que un robot que tenía adónde ir no ha conseguido nada: ni avanzar, ni girar, ni cargar. Un robot averiado o que está levantando una estantería no espera.

<img src="imagenes/visor-movil.png" alt="Un episodio en el móvil: el robot 3 acaba de entregar y los robots 0 y 2 se estorban" width="360">

Ese episodio tiene averías, energía y pedidos que llegan solos. Es `viewer/tests/episodes/eventful.swarm.json.gz`, uno de los que usan las pruebas.

La página está en inglés, como la línea de comandos. Filas, columnas, robots, estanterías y pasos se cuentan desde 0, igual que en los archivos.

### Sin ratón, o sin ver el plano

Todo se maneja con el tabulador, las flechas, la barra espaciadora y Entrar, porque los mandos son los del navegador. Lo que se dibuja también se escribe: la tabla, la descripción del robot elegido y, cuando está parado, una línea que lee en voz alta lo que ha pasado en el paso. Si el sistema pide menos movimiento, los robots saltan de casilla en casilla y nada arranca solo.

## Qué episodio enseñar

Un episodio bonito escogido a mano no dice cómo juega nadie. Con un archivo de resultados, el episodio lo decide una regla:

```sh
uv run swarmops replay record --rows episodes.jsonl.gz --pick median --output mediana.swarm.json.gz
```

`--pick` admite `best`, `median` y `worst`, por pedidos entregados. Si varios empatan, el primero del archivo; si son pares, el menor de los dos centrales. El episodio se juega de nuevo, y si no entrega lo que dice la fila, no se graba.

## Comprobar un episodio

`verify` juega otra vez las acciones del archivo y compara lo que sale con lo que dice: las huellas del estado, lo que hizo cada robot en cada paso y los pedidos. Si alguien cambia una acción en el paso 100, contesta:

```text
cambiado.swarm.json.gz: another episode since step 101: robot 0: events is none, and the file says MOVED
```

Si las reglas del juego ya no son las de entonces, no lo repite: daría otro episodio sin que nadie hubiera tocado nada.

```text
swarmops replay: it was played with version 2 of the rules of the game, and 'reference' follows version 1: the same actions would give another episode
```

Eso demuestra que las acciones dan ese episodio. Quién las eligió lo dice el archivo (`author`), y `verify` no lo comprueba.

## Qué lleva el archivo

`*.swarm.json.gz` es JSON comprimido. [`contracts/replay.py`](../src/swarmops/contracts/replay.py) lo define, y de ahí sale el [esquema](../viewer/schema/replay.schema.json) con el que lo lee el visor.

| Campo | Qué es |
|---|---|
| `recipe` | Lo que necesita el simulador para jugarlo otra vez: reglas, semillas, acciones y huellas |
| `author` | Quién movió los robots, cuánto podía ver y, si era una red, sus pesos y su entrenamiento |
| `floor` | El mapa |
| `columns` | Casilla, orientación, carga, destino, sucesos y energía de cada robot: el primer valor y después las diferencias |
| `orders` | Estantería, paso en que se pide, paso en que se entrega y robot que la entrega |

El primero de arriba, con dos robots y 500 pasos, ocupa unos 1.600 bytes. Con 16 robots que casi no paran, unos 12 kB.

Un archivo recortado, uno que se hincha hasta más de 32 MB, uno de otra versión o uno con un robot fuera del plano acaban en una frase que dice qué está mal, en la terminal y en la página.

## Lo que no hace

- El visor no simula. Si algo no está en el archivo, no lo sabe: por ejemplo, en qué pasos falló un sensor.
- Solo se prueba en Chrome.

## Cambiar el visor

Está en `viewer/`, en TypeScript, y hace falta Node 24. Las pruebas usan el Chrome que haya instalado.

```sh
cd viewer
npm ci
npm run build   # escribe src/swarmops/replay/viewer.html, que va en el commit
npm run check   # lo mismo que el CI
```

Los episodios con los que se prueba los escribe `uv run python tests/replay/viewer_episodes.py`. Si cambia `contracts/replay.py`, hay que rehacer el esquema con `uv run python -m swarmops.replay.schema viewer/schema/replay.schema.json` y los tipos con `npm run types`. Por qué está hecho así: [decisión 0006](decisiones/0006-episodios-y-visor.md).
