# 0001. Módulos separados y registros que se descubren solos

Diciembre de 2026. Aceptada.

## El problema

SwarmOps compara muchas piezas entre sí: simuladores, formas de repartir los pedidos, planificadores, redes, métricas. Cada una la puede escribir una persona distinta y a la vez que las demás. Si para añadir un planificador hay que tocar una lista central, el evaluador y la línea de comandos, todos acaban editando los mismos archivos. Y si una métrica pregunta quién está jugando, la comparación deja de ser justa.

## La decisión

**`contracts` es lo único que todos comparten.** Tiene los tipos y las firmas, y no importa nada del resto del proyecto.

**Añadir un componente es añadir un archivo.** Cada clase de componente tiene un registro, que importa todos los módulos de su carpeta; cada módulo se apunta solo al importarse:

```python
# src/swarmops/dispatchers/mine.py
@DISPATCHERS.add("mine", Options)
class Mine: ...
```

Desde ese momento se puede elegir por su nombre, `swarmops components` lo enseña y las pruebas de su clase, en `tests/contracts/`, lo examinan sin que nadie las toque. Las órdenes de la línea de comandos, los planos y los conjuntos de escenarios se encuentran igual. Con el código nativo pasa lo mismo: el `CMakeLists.txt` de la raíz incluye cada `cpp/*/CMakeLists.txt`.

**Hay importaciones prohibidas**, tampoco a través de otro módulo. `tests/test_imports.py` falla si aparece una:

| Quién | No puede importar | Por qué |
|---|---|---|
| `contracts` | Nada que no sea `contracts` | Si dependiera de alguien, no se podría compartir |
| `evaluation` | `learning`, `training` | Una métrica que conoce al jugador puede favorecerlo |
| `learning` | `simulators` | Los algoritmos se prueban con tensores hechos a mano y juegos de respuesta conocida |
| `simulators.reference` | Los módulos nativos | Es el árbitro del motor en C++: si compartieran código, compartirían los fallos |

**La referencia manda.** Hay un simulador en Python, lento y escrito regla a regla. Cuando otro simulador no coincida con él, el que está mal es el otro.

![Quién llama a quién en SwarmOps](../diagramas/modulos.svg)

Cada flecha es una llamada durante un episodio. Para que se pueda leer, faltan tres cosas: `contracts`, que usan todos; que `dispatchers`, `controllers` y `routes` también leen el estado del simulador; y dos registros que aún están vacíos, `action_rules` y `learning.learners`.

Todavía no hay ningún controlador que use `observer` y `guide`. Están para las políticas aprendidas, que son las únicas que no pueden mirar el almacén entero.

## Lo que cuesta

- Preguntar qué hay importa todos los módulos de una carpeta. Por eso un componente importa sus dependencias opcionales, como PyTorch, al construirse y no al registrarse. El CI ejecuta `demo` y `components` en una instalación sin extras.
- Un archivo dejado en una de esas carpetas se ejecuta. Quien puede escribir ahí ya puede cambiar el programa, así que no abre una puerta nueva, pero no conviene copiar allí código sin leerlo.
- Un nombre repetido no se detecta hasta que alguien usa el registro. Entonces es un error, no gana el último.

## Lo que se descartó

- **Puntos de entrada del paquete** (`entry_points`). Sirven para que otro paquete instalado añada componentes. Aquí obligarían a reinstalar después de añadir un archivo.
- **Una lista escrita a mano.** Es más fácil de seguir, pero todos los cambios chocarían en ella.
- **Un solo registro para todo.** El comprobador de tipos no podría saber qué devuelve `build`.
