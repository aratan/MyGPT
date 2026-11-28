# Test-Time Compute: profundidad recurrente y parada adaptativa

## Qué se ha implementado

MyGPT gasta más cómputo en inferencia **sin añadir ni un parámetro**: reutiliza
la pila de bloques Transformer varias veces por token, inyectando el embedding
de entrada en cada ciclo y midiendo cuánto cambia el estado oculto.

```rust
pub struct TestTimeConfig {
    pub extra_cycles: usize,   // ciclos adicionales; 0 = forward normal
    pub halt_tolerance: f32,   // 0.0 = sin parada adaptativa
}

impl GPT {
    pub fn forward_with_test_time(
        &self,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        test_time: TestTimeConfig,
    ) -> Result<(Tensor, usize)>; // (logits, ciclos ejecutados)

    pub fn generate_with_test_time(
        &self,
        prompt: &[u32],
        config: &GenerationConfig,
        test_time: TestTimeConfig,
    ) -> Result<Vec<u32>>;
}
```

`CudaGPT` expone las mismas firmas y `gpt_chat` las usa con:

```bash
./target/release/gpt_chat --model ... --tokenizer ... \
  --prompt "..." --ttc-cycles 3 --ttc-tolerance 0.01
```

- `--ttc-cycles N` (0–32): pasadas extra de la pila de bloques.
- `--ttc-tolerance x`: si el cambio relativo L2 del estado oculto entre ciclos
  cae por debajo de `x`, se detiene aunque queden ciclos. `0` lo desactiva.

Con `--ttc-cycles 0` (defecto) el camino es exactamente el forward de siempre;
los tests comprueban igualdad bit a bit en CPU.

## Cómo funciona

1. `h0 = embedding(tokens) + posiciones`.
2. Primera pasada por todos los bloques: `h1 = blocks(h0)`.
3. Por cada ciclo extra: `h ← blocks(h + h0)`. La inyección residual evita que
   la representación se aleje del contenido de entrada al reutilizar pesos.
4. Tras cada ciclo extra se calcula `||h_nuevo − h_anterior||₂ / ||h_anterior||₂`.
   Si es menor que la tolerancia, se para; si no, se continúa hasta
   `extra_cycles`.
5. LayerNorm final y proyección de logits.

No hay puertas de halting entrenables: la decisión es determinista y depende
solo del estado. Esto mantiene el checkpoint y el entrenamiento actuales sin
cambios de formato. La contrapartida es que la parada es **a nivel de secuencia**
(todos los tokens del lote comparten el número de ciclos), no por token.

## Entrenamiento con profundidad recurrente

`gpt_train --train-ttc-cycles N` muestrea una profundidad entre 1 y `N` en cada
batch y hace backward a través de todas las pasadas. Los pesos son compartidos:
los gradientes de cada bloque se acumulan en cada ciclo y la inyección residual
recibe la suma de los gradientes de todos los ciclos.

```bash
./target/release/gpt_train ... --train-ttc-cycles 4
```

- `N = 1` es el entrenamiento original de una pasada.
- La pérdida corresponde al forward con el mismo número de ciclos (test exacto).
- Gradientes CPU/CUDA coinciden (< `5e-4`) con 3 ciclos; la pérdida baja en
  pasos de AdamW con `N = 2`.
- En CUDA, con más de un ciclo se usa gradient checkpointing: se guardan las
  entradas de bloque/ciclo y se recomputa una cinta por bloque durante el
  backward. La memoria de activaciones deja de crecer con las capas retenidas
  completas, a cambio de un forward extra por bloque.

La parada adaptativa actual sigue siendo por umbral de cambio de estado, no una
puerta entrenada. Un halting aprendido (ACT) requiere parámetros nuevos,
pérdida de ponderación por ciclo y un checkpoint v2; queda fuera de este cambio.

## Best-of-N

`GPT::generate_best_of_n(prompt, config, n)` genera `n` continuaciones con
semillas derivadas, puntúa cada una con `mean_log_probability` (teacher forcing)
y devuelve la de mayor verosimilitud media. En `gpt_chat`:

```bash
./target/release/gpt_chat ... --strategy sampling --best-of-n 4
```

El scoring usa la referencia CPU del mismo checkpoint; con `--device cuda` la
generación de candidatos es GPU y la puntuación CPU. Para respuestas discretas,
la misma API sirve de base para self-consistency agrupando candidatos idénticos.

## Validación

- CPU: `forward_with_test_time(extra=0)` es idéntico a `forward`; con dos
  ciclos ejecuta 3 pasadas y produce logits finitos; con tolerancia enorme
  corta tras el primer ciclo extra (2 pasadas); el límite de 32 ciclos se
  rechaza.
- CUDA (RTX 4060, sm_89): mismos ciclos que CPU y logits con diferencia máxima
  < `2e-4`; la parada adaptativa coincide; la generación CPU/CUDA con TTC
  produce la misma secuencia.
- CLI: `--ttc-cycles 2` funciona en CPU y CUDA con salida idéntica;
  `--ttc-cycles 33` devuelve error explícito.

## Por qué no se añaden MoE, MLA ni atención híbrida aquí

El propio análisis lo recomienda para un motor desde cero:

- **MoE de grano fino** exige enrutador, pérdida de balanceo, capacidad por
  experto, entrenamiento distribuido y kernels de scatter; además cambia el
  formato de checkpoint y el backward. Es un proyecto en sí mismo.
- **MLA** requiere kernels de compresión/descompresión de KV y una KV cache
  rediseñada; MyGPT aún no tiene KV cache ni en MHA.
- **Atención híbrida tipo Mamba/Gated DeltaNet** necesita kernels de scan y
  estados recurrentes por capa, imposibles de validar contra la referencia CPU
  sin una implementación completa paralela.

La arquitectura actual de MyGPT es un GPT denso con self-attention causal multi-cabeza,
LayerNorm y MLP Linear → GELU → Linear. No implementa GQA, SwiGLU, RMSNorm ni RoPE.
El TTC recurrente se integra sobre los bloques existentes sin añadir parámetros
ni cambiar el formato de pesos u optimizer.

## Limitaciones

- El modelo debe entrenarse con profundidad recurrente para obtener mejoras de
  calidad; aplicar ciclos extra a un modelo entrenado con una sola pasada es
  experimental y puede degradar la salida.
- En CUDA, la comprobación de halting descarga el estado oculto una vez por
  ciclo extra. Sin halting no hay transferencias adicionales.
- La generación sigue recalculando el contexto completo y descargando logits
  para sampling: no hay KV cache ni sampling residente.
- `extra_cycles` se aplica por igual a todas las posiciones del lote.

## Próximos pasos posibles

1. Entrenar con ciclos aleatorios y halting aprendido (ACT/universal transformer).
2. Halting por token con una puerta ligera y umbral calibrado.
3. Best-of-N/self-consistency como otra forma de gastar cómputo en inferencia.
4. KV cache antes de plantear MLA.
