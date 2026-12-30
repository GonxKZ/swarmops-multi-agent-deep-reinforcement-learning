# 0003. Azar por contador e hilos que no comparten nada

Diciembre de 2026. Aceptada.

## El problema

Un episodio tiene que salir igual solo, en un lote, con un hilo o con cuatro, hoy y dentro de un año. Y dos formas de controlar los robots solo se pueden comparar si reciben los mismos pedidos.

Un generador que avanza no lo permite. Cada sorteo depende de cuántos ha habido antes: si un robot entrega un paso más tarde, cambian las averías de todos los demás. Si lo comparten varios hilos, también depende de cuál llega primero.

## La decisión

**Un sorteo es una función** de la semilla, el almacén, el episodio, el paso, para qué es y un índice. Se calcula con Philox4x64-10, un generador hecho para eso. Nadie guarda por dónde va, y se puede empezar en cualquier episodio.

**Hay dos semillas.** `demand_seed` decide los pedidos y `seed`, todo lo demás.

**Las reglas solo usan enteros.** Una probabilidad es un umbral de 64 bits. Un número menor que *n* es la parte alta de `sorteo × n`.

**Los almacenes se reparten enteros.** Cada hilo juega un tramo seguido y escribe solo en sus filas y en su cuaderno. El grupo de hilos es propio (`cpp/core/src/pool.cpp`), y el que llama trabaja también.

**Un lote es de un hilo de Python a la vez.** Al segundo se le devuelve un error en vez de hacerle esperar.

Cómo se numeran los sorteos está en [motor.md](../motor.md#el-azar-por-contador).

## Lo que cuesta

- Los números de los usos no se pueden cambiar nunca: cambiaría todos los episodios guardados.
- Philox da cuatro números de una vez, y para pedir uno se calculan los cuatro. `Draws` se queda con los que sobran para quien pida el siguiente.
- La parte alta del producto favorece a unos valores sobre otros, en menos de 2⁻⁶⁴. No se nota, y a cambio cada sorteo gasta siempre un número.
- Con pocos almacenes los hilos no ayudan, porque despertarlos cuesta más que jugar. Por defecto hay uno.

## Lo que se descartó

- **`std::mt19937` en cada almacén.** Avanza, que es el problema, y su estado son 624 palabras por almacén.
- **Las distribuciones de `<random>`.** El estándar [deja sus algoritmos a cada biblioteca](https://eel.is/c++draft/rand.dist.general), y con otro compilador saldría otro episodio.
- **OpenMP.** ThreadSanitizer no entiende cómo se sincroniza el de GCC y avisa de carreras que no existen, así que no se podría demostrar que no las hay. PyTorch trae además el suyo, y habría dos en el mismo proceso.
- **Repartir los robots de un almacén entre hilos.** Un paso dura menos que despertar a un hilo, y los conflictos obligan a esperarse.
