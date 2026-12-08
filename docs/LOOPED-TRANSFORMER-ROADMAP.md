# MyGPT — evolución a Looped Transformer

**Estado:** implementación CPU/CUDA y checkpoint v2 en la rama; PR #38 abierta. Pendientes: evaluación de calidad/coste controlada y aceptación física RTX 4060. No afirma que GPT-6 Astra use esta arquitectura.  
**Seguimiento:** [issue #37](https://github.com/aratan/MyGPT/issues/37).  
**Baseline:** release v0.1.14 en `main`.

## 1. Hallazgo: MyGPT ya tiene recurrencia entrenable

La implementación existente no parte de cero:

- `GPT::forward_features_with_test_time` reutiliza la pila `self.blocks` en ciclos sucesivos e inyecta la representación de entrada.
- `GPT::backward_with_cycles` propaga gradientes por las iteraciones y acumula gradientes sobre los mismos parámetros.
- `gpt_train --train-ttc-cycles N` muestrea una profundidad entre 1 y N por batch.
- `CudaGPT` tiene forward y backward recurrentes, incluido gradient checkpointing para ciclos múltiples.
- `TestTimeConfig` controla profundidad de inferencia y parada por tolerancia.
- `docs/TEST_TIME_COMPUTE.md` y los tests ya describen y cubren esta funcionalidad.

Por tanto, no se debe volver a implementar un bucle recurrente genérico ni duplicar el motor de entrenamiento.

## 2. Diferencia arquitectónica pendiente

El diseño actual repite **toda la pila** de bloques. Su topología conceptual es:

`Embedding → [B bloques] × R → FinalNorm → LM Head`

La siguiente evolución a evaluar es una topología configurable tipo prelude/core/coda:

`Embedding → Prelude(P) → [Core(K)] × R → Coda(C) → FinalNorm → LM Head`

- Prelude: transforma el input una vez.
- Core: pequeño stack con pesos compartidos entre iteraciones.
- Inyección: el estado/input original se incorpora en cada iteración mediante una operación explícita y estable.
- Coda: procesa el estado final una vez antes de la cabeza de lenguaje.
- R: profundidad recurrente configurable durante entrenamiento e inferencia.

La configuración debe garantizar que P, K y C sean particiones válidas de los bloques físicos y que el número de aplicaciones lógicas sea P + K·R + C. No se deben crear copias de parámetros por iteración.

## 3. Configuración inicial implementada

`src/looped.rs` incorpora `LoopedTopology`, una configuración inmutable con `prelude_layers`, `core_layers` y `coda_layers`. Valida que Core no esté vacío y que los tres segmentos formen una partición contigua y exacta de los bloques físicos. Expone rangos de ejecución y calcula las aplicaciones lógicas con comprobación de overflow. La configuración legacy se representa como P=0, K=todas las capas, C=0. Incluye pruebas unitarias de legacy, rangos, particiones inválidas y ciclos inválidos. La configuración ya está conectada al forward/backward CPU y CUDA. El forward ejecuta Prelude una vez, Core por ciclo y Coda una vez; el backward manual y el backward CUDA con gradient checkpointing acumulan gradientes sobre los mismos bloques físicos y propagan las contribuciones de la inyección. `CudaGPT` importa la topología del modelo CPU y reutiliza los kernels existentes. `gpt_train` expone `--prelude-layers`, `--core-layers` y `--coda-layers` (los tres juntos); al reanudar, si se omiten, conserva la topología guardada, y si se indican, la cambia explícitamente. `gpt_chat --ttc-cycles N` controla la profundidad recurrente de inferencia sobre esa topología persistida. La persistencia del modelo usa versión 2 con P/K/C; la versión 1 se carga como topología legacy. El bundle transaccional no cambia de formato porque conserva la sección de modelo opaca.

La configuración de entrenamiento puede expresarse, por ejemplo, con `--num-layers 4 --prelude-layers 1 --core-layers 2 --coda-layers 1`; `--train-ttc-cycles N` fija la profundidad máxima muestreada por batch. Al chatear, `--ttc-cycles N` fija los ciclos de inferencia. Los tres segmentos P/K/C deben indicarse juntos y sumar exactamente el número de capas físicas.

La auditoría de `GPT::forward_cached` y `CudaGPT::forward_cached` confirma que hay una KV cache por bloque físico. El orden contiguo Prelude → Core → Coda conserva esa correspondencia y permite mantener el camino de caché de una sola pasada.

## 4. Estado de implementación

- [x] Configuración Prelude/Core/Coda y validación de particiones.
- [x] Forward y backward manual CPU.
- [x] Forward y backward CUDA reutilizando los kernels y el gradient checkpointing.
- [x] Versión 2 del archivo de modelo y migración de archivos v1 a legacy.
- [x] Tests CPU de forward/backward, gradiente del Core por diferencias finitas, round-trip/migración; test de paridad CPU/CUDA condicionado a disponibilidad de GPU.
- [x] Añadir y ejecutar harness CPU reproducible con igual número de aplicaciones lógicas de bloques; registrar mediana, rango y tokens/s.
- [ ] Completar comparación de calidad/coste con presupuestos y métricas de evaluación controlados.
- [ ] Validación física en RTX 4060 (issue #2), reservada para el final.

## 5. Decisiones de implementación adoptadas

1. Se conserva TTC legacy como baseline y default; no se cambia sin evidencia. La CLI permite configurar P/K/C y persiste la selección en el archivo del modelo.
2. La topología es explícita y versionada; no se infiere silenciosamente del número de capas.
3. El primer perfil P/K/C admite Core recurrente compartido y no introduce halting aprendido.
4. Forward CPU y backward manual recorren Prelude/Core/Coda; el Core acumula gradientes entre iteraciones y las inyecciones propagan gradientes al embedding.
5. CUDA aplica la misma semántica reutilizando los kernels y el gradient checkpointing existentes.
6. El archivo del modelo v2 persiste P/K/C y migra v1 a legacy; el bundle transaccional conserva su formato.
7. Las pruebas cubren legacy, particiones inválidas, gradiente numérico, round-trip y paridad CPU/CUDA condicionada a GPU.
8. El benchmark iguala las aplicaciones lógicas de bloques; la evaluación de calidad/coste queda pendiente antes de cambiar el modo predeterminado.

## 6. Fuera del primer incremento

- Halting aprendido / ACT y parada independiente por token.
- Estados recurrentes separados o inicialización latente aprendida.
- MoE, MLA, GQA, RoPE, RMSNorm o cambios de kernel no necesarios para la topología.
- Optimización CUDA adicional y benchmarks locales de RTX 4060; la aceptación física sigue en issue #2.

## 7. Criterios de aceptación

- Topología prelude/core/coda configurable y validada.
- Core con parámetros físicamente compartidos en todas las iteraciones.
- Entrenamiento CPU con backward correcto a través de R iteraciones.
- Implementación CUDA con semántica equivalente y pruebas automatizadas.
- Checkpoints versionados y compatibilidad demostrada con v0.1.14.
- Tests y CI verdes; benchmark reproducible frente al baseline.
- Documentación de limitaciones y resultados; no declarar mejora de calidad sin medición.

El benchmark está disponible como `cargo run --release --example looped_transformer_bench`. Compara TTC legacy (4 bloques × 3 ciclos) con Prelude/Core/Coda (1 Prelude + 2 Core × 5 ciclos + 1 Coda), igualando 12 aplicaciones lógicas de bloques por forward y reutilizando el mismo buffer de tokens. El harness ejecuta 5 rondas de 100 forwards por topología y usa la mediana. Dos ejecuciones `ubuntu-latest` de GitHub Actions, cada una con 5 rondas de 100 forwards: run #297, legacy 1,632 ms/forward (1,628–1,757 ms; 19.613,6 tokens/s) frente a Prelude/Core/Coda 1,635 ms (1,629–1,658 ms; 19.576,5 tokens/s); run #299, legacy 2,657 ms (2,652–2,663 ms; 12.044,5 tokens/s) frente a Prelude/Core/Coda 2,661 ms (2,659–2,677 ms; 12.024,0 tokens/s). Ambas configuraciones ejecutan 12 aplicaciones lógicas de bloques por forward. La diferencia relativa de mediana fue +0,18 % y +0,15 %, respectivamente. Los rangos se solapan o casi se solapan, mientras que la latencia absoluta cambia mucho entre ejecuciones del runner; no hay evidencia de mejora ni penalización relevante. Son medidas orientativas, no una comparación en hardware fijo; no justifican cambiar el default.

## 8. Referencias técnicas

- [Huginn: Scaling up Test-Time Compute with Latent Reasoning](https://arxiv.org/abs/2502.05171).
- [Universal Transformers (ICLR 2019)](https://research.google/pubs/universal-transformers/).
- [Looped Transformers: When Does Recurrence Pay Off?](https://arxiv.org/abs/2611.35712).

La relación de estos trabajos con GPT-6 Astra es únicamente contextual: OpenAI no ha publicado una especificación arquitectónica que permita afirmar que Astra implementa Huginn o este diseño concreto.
