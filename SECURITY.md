# Seguridad

## Avisar de un fallo

Usa el [aviso privado de vulnerabilidades](https://github.com/GonxKZ/swarmops-multi-agent-deep-reinforcement-learning/security/advisories/new) de GitHub, no una incidencia pública. Cuenta qué commit has usado, cómo se repite y qué puede conseguir alguien con ello.

Todavía no hay versiones publicadas. Los arreglos van a la rama `main`.

## Lo que recibe de fuera

SwarmOps es un programa local: no abre puertos ni usa la red.

| Entrada | Qué se hace con ella |
|---|---|
| Nombres de planos y de conjuntos | Solo se abre un archivo si su nombre está en la lista de los que trae el paquete. Una ruta o un `../` no sirven |
| Archivos TOML de planos y conjuntos | Se validan claves, tipos y límites. El plano tiene que dar la huella que apuntó el conjunto |
| Opciones de la línea de órdenes | Se validan con los tipos del componente antes de construirlo |
| Reglas del almacén | Cada número tiene un límite, para que ningún contador del estado se desborde |
| Copias de un almacén, en `Simulator.restore` | Son JSON, no objetos de Python. Se comprueba que no estén dañadas, que vengan del mismo almacén y que sus cuentas cuadren: dónde está cada robot y cada estantería, los totales y la energía con los pasos jugados, y los pedidos con los que se han creado |

La huella de una copia sirve para detectar daños, no engaños: quien cambie el archivo puede volver a calcularla. Por eso se revisa además lo que dice. Lo que pasa esa revisión se puede jugar hasta el final sin que se desborde ningún contador, pero nada demuestra que el almacén llegara a ese estado.

Los componentes son código de Python que se ejecuta al descubrirlos. No copies en `src/swarmops` archivos que no hayas leído.

## Lo que se comprueba

En cada PR y una vez por semana, porque aparecen avisos nuevos aunque aquí no cambie nada:

- contraseñas en todo el historial, con Gitleaks;
- código peligroso, con Bandit y Semgrep;
- dependencias con fallos conocidos y licencias, con pip-audit y Trivy, también dentro de la imagen;
- flujos de trabajo e imagen, con actionlint, zizmor y Hadolint.

Además, en cada PR el código nativo pasa por clang-tidy, por los sanitizers de memoria, de aritmética y de hilos, y por un minuto de entradas al azar.

`make security` pasa esa lista en local. Trivy y Semgrep informan a sus autores de cómo se usan si no se les dice que no; aquí van con ese aviso apagado.

Las versiones de las dependencias están fijadas con su huella en `uv.lock`, y las imágenes y las acciones de GitHub, por la suya. Dependabot propone las nuevas cada semana, cuando llevan al menos siete días publicadas. Lo que se ha leído y aceptado está en `.github/trivyignore.yaml`, con el motivo y la fecha en que deja de valer.
