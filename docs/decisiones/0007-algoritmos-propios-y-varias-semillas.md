# 0007. Algoritmos propios y varias semillas en una red

Diciembre de 2026. Aceptada.

## El problema

El proyecto compara cinco algoritmos de aprendizaje. Esa comparación pide dos cosas que tiran en direcciones contrarias:

- **Que entre dos algoritmos solo cambie el algoritmo.** Si uno usa otra red, otro orden de los datos u otra forma de empezar, no se sabe qué ha marcado la diferencia.
- **Muchas repeticiones.** El mismo algoritmo con otra semilla da otro resultado, así que cada configuración se entrena varias veces. Las redes son pequeñas, de unos 40.000 pesos, y una sola no da trabajo suficiente a una tarjeta gráfica.

## La decisión

**Los cinco están escritos aquí, sobre PyTorch.** Son dos clases: `PPO`, con crítico central o sin él, y `QLearning`, con tres formas de juntar a los robots. La red, la memoria, los mensajes, el optimizador y la política que se guarda son el mismo código para todos. [algoritmos.md](../algoritmos.md) cuenta qué hace cada uno.

**Varias semillas se entrenan a la vez, en los mismos tensores.** Cada peso tiene forma `[S, entrada, salida]` y cada dato empieza por la dimensión de la semilla. Siguen siendo ejecuciones independientes por tres reglas:

- La pérdida es la suma de las de todas las semillas, no la media: el gradiente de cada una es el que tendría sola.
- El gradiente se recorta por semilla. Con una norma para todas, una semilla con un gradiente grande frenaría a las demás.
- Cada semilla tiene sus propios números al azar para los pesos con los que empieza, las acciones y el orden de los datos.

Tres semillas juntas acaban con los pesos que tendrían por separado, y si una se llena de valores que no son números, las otras no cambian ni en un bit. Hay una prueba de cada cosa para los cinco algoritmos.

**Cada semilla puede llevar su propia tasa de aprendizaje, entropía y exploración.** Así un ajuste prueba todas sus configuraciones en un lote. `torch.optim.Adam` tiene una sola tasa por tensor, de modo que `Optimiser` escribe Adam con una por semilla; una prueba lo compara paso a paso con el de PyTorch.

**TorchRL hace de árbitro.** Se instala solo para las pruebas, que exigen los mismos números en la ventaja y en los mezcladores de `vdn` y `qmix`.

## Lo que cuesta

- **Mantener los algoritmos.** Un error en uno no rompe nada: solo aprende peor. Por eso hay valores calculados a mano y juegos con respuesta conocida, que son más código que los propios algoritmos.
- **Las semillas de un lote comparten la forma de la red.** Para comparar dos tamaños hacen falta dos lotes.
- **Empiezan y acaban juntas.** No se puede parar solo una.
- **En precisión simple no salen los mismos bits que por separado**, porque el tamaño del lote cambia el orden de las sumas. La igualdad se comprueba en precisión doble, con una tolerancia de una millonésima.

## Lo que se descartó

- **TorchRL y BenchMARL.** Traen los cinco algoritmos, pero cada ejecución entrena una semilla. Además, el proyecto dependería de `tensordict`, que cambia de una versión menor a otra: TorchRL 0.15 exige la 0.15.
- **EPyMARL**, que es de donde salen las cifras publicadas de RWARE. Recoge los datos con un proceso de Python por almacén, y aquí el simulador ya da miles de almacenes en un solo paso.
- **`torch.func.vmap`.** Hace lo mismo sin escribir la dimensión de la semilla. A cambio, los números al azar de cada semilla y el recorte por semilla quedan escondidos, y son justo lo que hay que poder comprobar. A mano es un `torch.baddbmm` en una sola clase, `Dense`.
- **Un proceso por semilla.** Cada uno reserva su propia memoria en la tarjeta, que tiene que ir cambiando de uno a otro. NVIDIA tiene [MPS](https://docs.nvidia.com/deploy/mps/index.html) para reducir esos cambios, a cambio de tener otro servicio en marcha.
