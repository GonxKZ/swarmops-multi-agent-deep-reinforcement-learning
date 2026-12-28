# Cómo contribuir

El código, los commits y los PR se escriben en inglés; la documentación, en español.

## Preparar el entorno

```sh
make setup     # el paquete, PyTorch para CPU, los demás extras y las herramientas
make check     # todo lo que se puede comprobar sin Docker
make security  # contraseñas, código peligroso, fallos conocidos, licencias, flujos de trabajo y la imagen
```

`make` sin nada detrás enseña las órdenes sueltas, y el CI ejecuta esas mismas.

- `make check` compila con GCC y con Clang. Si solo tienes GCC, `make native COMPILERS=g++` pasa las pruebas de C++; `make fuzz` y `make tidy` necesitan Clang.
- `make security` necesita Docker y red.
- `uv sync` a secas no trae PyTorch. El extra `cuda` instala la versión para tarjetas NVIDIA, y no se puede tener a la vez que `cpu`.

## Añadir un componente

Basta con un archivo. Este reparto se podría elegir en cuanto se guarda, sin reinstalar nada:

```python
# src/swarmops/dispatchers/mine.py
from swarmops.contracts.config import Strict
from swarmops.dispatchers import DISPATCHERS


class Options(Strict):
    patience: int = 10


@DISPATCHERS.add("mine", Options)
class Mine:
    """What `Dispatcher` asks for, in contracts/control.py."""
```

```sh
uv run --no-sync swarmops components                                       # aparece en la lista
uv run --no-sync swarmops demo --dispatcher mine:patience=5                # juega un episodio, dos veces
uv run --no-sync pytest tests/contracts/test_dispatchers.py -k mine        # lo que se le exige a cualquiera
```

| Carpeta de `src/swarmops` | Qué se registra | Lo que tiene que cumplir |
|---|---|---|
| `simulators` | `SimulatorFactory` | `tests/contracts/test_simulators.py` |
| `dispatchers` | `Dispatcher` | `tests/contracts/test_dispatchers.py` |
| `controllers` | `Controller` | `tests/contracts/test_controllers.py` |
| `evaluation/metrics` | `Metric` | `tests/contracts/test_metrics.py` |
| `action_rules` | `ActionRule` | Aún no hay ninguna |
| `learning/learners` | `LearnerFactory` | Aún no hay ninguno |

- Lo que no viene con `uv sync`, como PyTorch, se importa dentro de la función que construye el componente. Si no, las órdenes dejarían de funcionar sin ello.
- Si no se puede construir sin opciones, pon un ejemplo en `EXAMPLES`, en el archivo de pruebas de su clase.
- Las órdenes de `cli/commands`, los planos de `maps/plans` y los conjuntos de `maps/suites` se añaden igual: un archivo cada uno.

## Añadir código nativo

Una carpeta `cpp/<nombre>` con su `CMakeLists.txt` es un módulo más: `uv sync` lo compila y lo instala como `swarmops._<nombre>`. Las funciones para declarar el módulo, sus pruebas y sus entradas al azar están en `cmake/Swarmops.cmake`, y `cpp/core` sirve de ejemplo. Después de cambiar una firma, `make stubs` vuelve a escribir los tipos que lee Pyright.

## Reglas del almacén

- Los números de `contracts/grid.py` están en los archivos que se guardan. Un significado nuevo lleva un número nuevo; los que hay no se renumeran.
- Si las mismas entradas dan otro episodio, sube `RULES_VERSION` y explica por qué en el PR. `tests/contracts/test_simulators.py` guarda dos episodios que lo notan.
- La dinámica no usa coma flotante: las probabilidades entran como umbrales enteros. Así el resultado no depende del compilador ni del procesador.

## Pruebas

Escribe primero la que falla. Para no repetir trabajo:

- `rware_maps` y `drawn_maps`, en `tests/conftest.py`, son los mapas de RWARE y unos cuantos dibujados a mano;
- `tests/strategies.py` genera almacenes y partidas al azar;
- `tests/staging.py` pone un almacén en la situación que haga falta;
- `tests/recording.py` juega un episodio en el que pasan cosas y lo graba.

Las que pasan de diez segundos llevan la marca `slow`: `uv run --no-sync pytest -m 'not slow'` las deja fuera. El CI las ejecuta todas.

## El PR

Una rama por cambio, con commits pequeños que compilan y pasan las pruebas. El título sigue [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/), por ejemplo `fix(simulators): count the wait from the first step`. La rama principal solo exige una comprobación, `required`, que falla si falla cualquiera de las otras.
