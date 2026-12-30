# SwarmOps

[![CI](https://github.com/GonxKZ/swarmops-multi-agent-deep-reinforcement-learning/actions/workflows/ci.yml/badge.svg)](https://github.com/GonxKZ/swarmops-multi-agent-deep-reinforcement-learning/actions/workflows/ci.yml)

SwarmOps simula un almacén en el que varios robots recogen estanterías, las llevan a una estación y las devuelven, todos por los mismos pasillos. Servirá para comparar robots que aprenden a coordinarse con algoritmos clásicos de planificación, en los mismos almacenes, con los mismos pedidos y las mismas posiciones de salida.

## Estado

El proyecto está empezando. Hoy funciona esto:

- **`reference`**, un simulador con todas las reglas del almacén. Es lento, porque está escrito para poder leerlo regla a regla, y servirá de árbitro del motor rápido. Las pruebas juegan los mismos episodios con él y con [RWARE](https://github.com/semitable/robotic-warehouse) 2.0.0, el almacén en el que se basa, y comparan cada paso.
- **`ghost`**, el mismo almacén con robots que se atraviesan. La diferencia con el anterior es lo que cuesta estorbarse.
- **`nearest`**, un reparto que da a cada robot el pedido que tiene más cerca, y **`uncoordinated`**, un controlador que manda a cada robot por su camino más corto sin mirar a los demás.
- Un núcleo en C++20 con los números al azar, las distancias y las señas que distinguen a los robots.
- Lo que recibe una política según cuánto se le deje saber: solo la ventana de 3×3 casillas de cada robot, o también adónde va y por dónde se acerca.
- Episodios que se repiten: cada 50 pasos se guarda una huella del estado, y al volver a jugar tienen que salir las mismas.

Faltan el motor rápido, el generador de mapas, los planificadores, las políticas aprendidas, el visor y las comparaciones. **Todavía no hay resultados**: los números de esta página solo enseñan cómo se usa el programa.

## Probarlo

Hacen falta Linux en un procesador x86-64, Git, [uv](https://docs.astral.sh/uv/getting-started/installation/) (probado con las versiones 0.12.16 y 0.14.0) y un compilador de C++20 (probado con GCC 14 y 15 y con Clang 21). uv instala Python y las dependencias: unos 160 MB de descarga con las herramientas de desarrollo. No hace falta GPU.

```sh
git clone https://github.com/GonxKZ/swarmops-multi-agent-deep-reinforcement-learning.git
cd swarmops-multi-agent-deep-reinforcement-learning
```

```bash
uv sync --locked
uv run swarmops demo
uv run swarmops components
```

`demo` juega un episodio, lo mide, lo juega otra vez desde cero y comprueba que es el mismo:

```text
map demo, 10 x 5: 2 robots, 500 steps
..........
.XX....XX.
.XX....XX.
..........
....GG....
simulator reference, dispatcher nearest, controller uncoordinated
  deliveries          16
  throughput          0.032
  orders_per_hour     23.04
played again, it is the same episode: its 11 digests match
```

En el mapa, `X` es una estantería, `G` una estación y `.` un pasillo. `deliveries` son los pedidos entregados; `throughput`, los que se entregan por paso; y `orders_per_hour` supone que un paso dura 5 segundos, como hace [TA-RWARE](https://github.com/uoe-agents/task-assignment-robotic-warehouse/blob/6109c33/scripts/run_heuristic.py). No es una medida: cada plano puede llevar otra duración.

`components` enseña las piezas que hay. Cualquiera se puede probar en la demostración:

```bash
uv run swarmops demo --simulator ghost
```

Ahí se entregan 45 pedidos en vez de 16. En `reference`, los dos robots se encuentran de frente a los 182 pasos y se quedan así hasta el final, porque `uncoordinated` no sabe ceder el paso. Resolver eso es de lo que trata el proyecto.

## Limitaciones

- `uncoordinated` se atasca, como se acaba de ver. Está para medir desde dónde se parte.
- `nearest` no manda a nadie a cargar: con la energía encendida, los robots se acaban parando.
- Los costes de energía son números puestos a mano, no medidos en un robot.
- `reference` no sirve para entrenar ni para medir velocidad.

## Más

- [El problema, escrito con precisión](docs/formulacion.md): qué pasa en un paso, qué sabe cada robot y qué se mide.
- [Módulos separados y registros](docs/decisiones/0001-modulos-y-registros.md): cómo está dividido el código y por qué.
- [Cómo contribuir](CONTRIBUTING.md): preparar el entorno, pasar las comprobaciones y añadir una pieza.
- [Seguridad](SECURITY.md): cómo avisar de un fallo y qué hace el programa con lo que recibe de fuera.

`swarmops` no usa la red: el CI ejecuta la demostración en un contenedor sin ella. Tampoco informa a nadie de su uso.

## Licencia

El código se publica con licencia [MIT](LICENSE). Los datos y los modelos de terceros conservan la suya y no se incluyen en el repositorio.
