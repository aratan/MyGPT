# Backend CUDA y entrenamiento GPU

Estado: backend experimental integrado en la PR #19. La CI estándar se ejecuta
en runners host sin GPU NVIDIA garantizada; sus resultados no sustituyen las
pruebas físicas en una GPU compatible.

## Arquitectura

El backend está escrito en Rust y carga dinámicamente CUDA Driver API, NVRTC y
cuBLAS. Los kernels CUDA C se compilan en runtime: no se necesita `nvcc`,
`build.rs` ni CMake para compilar el proyecto.

La ruta de entrenamiento CUDA conserva en VRAM:

- Pesos del modelo.
- Activaciones del forward mediante `ActivationTape`.
- Gradientes acumulados por parámetro.
- Primer y segundo momento de AdamW.

El orden de parámetros es canónico y compartido con el modelo CPU. Las
transferencias host/device se reservan para importar pesos, exportar checkpoints
y operaciones explícitas de interoperabilidad. La pérdida escalar y los
resultados de evaluación se pueden leer en host.

## Compilación y selección de dispositivo

Compila los binarios con el feature CUDA:

```bash
cargo build --release --features cuda --bins
```

Entrenamiento:

```bash
./target/release/gpt_train \
  --corpus data/conversations.txt \
  --tokenizer artifacts/tokenizer.bpe \
  --device cuda \
  --steps 20 --batch-size 2 --context-length 64 \
  --embedding-dim 128 --num-heads 4 --num-layers 2 --mlp-hidden-dim 256 \
  --max-seq-len 64 \
  --output-model artifacts/model.bin \
  --output-optimizer artifacts/model_adamw.bin \
  --output-state artifacts/model.bin.data
```

Inferencia:

```bash
./target/release/gpt_chat \
  --model artifacts/model.bin \
  --tokenizer artifacts/tokenizer.bpe \
  --device cuda \
  --mode chat --prompt "Hola" --max-tokens 32
```

Los valores admitidos son:

- `--device auto`: usa CUDA si el binario tiene el feature habilitado y hay un
  dispositivo disponible; en caso contrario selecciona CPU.
- `--device cpu`: fuerza la ruta CPU.
- `--device cuda`: exige CUDA y devuelve un error explícito si no está
  disponible. No hace fallback silencioso.

## Entrenamiento, checkpoints y reanudación

El backward CUDA cubre proyecciones lineales (cuBLAS transpuesto), GELU,
LayerNorm, atención causal, cross-entropy con máscara y scatter-add de
embeddings. Los gradientes se acumulan en buffers de dispositivo.

`CudaOptimizerState` mantiene AdamW en VRAM, calcula la norma global y aplica
gradient clipping. Los checkpoints exportan pesos y momentos del optimizador;
la reanudación restaura también el contador de pasos de AdamW, evitando
reinicializar el estado adaptativo.

El monitor compartido CPU/CUDA observa pérdida, norma de gradientes, validación
y entropía. Puede omitir pasos anómalos, restaurar el último checkpoint escrito
en disco reduciendo el learning rate, detenerse por early stopping o abortar
ante anomalías repetidas. La validación y la entropía se comprueban según
`--eval-every`; los checkpoints periódicos dependen de `--save-every`.

Detalles de las decisiones y límites: [TRAINING-MONITOR.md](TRAINING-MONITOR.md).

## Validación registrada

La PR #19 registra pruebas físicas en una NVIDIA RTX 4060 Laptop (sm_89,
driver 13.5):

- `cargo test --all-targets --all-features --locked`: 30 tests de librería y
  14 tests de integración.
- Diferencia de gradientes CPU/CUDA inferior a `2e-4`.
- Diferencia de actualización AdamW CPU/CUDA inferior a `2e-5`.
- Diferencia de entropía CPU/CUDA inferior a `1e-4`.
- Entrenamiento CUDA de prueba con evaluación y checkpoints, seguido de
  reanudación conservando el paso de AdamW.
- Generación greedy CUDA idéntica a la referencia CPU.
- `--device cuda` sin feature CUDA produce un error explícito; `auto`
  selecciona CUDA en el equipo de validación.
- El monitor se probó con una tasa de aprendizaje patológica y con una
  configuración normal sin falsos positivos.

Estas cifras describen la validación registrada en la PR; vuelve a ejecutar
las pruebas en tu equipo para validar el driver, las bibliotecas y la GPU
instalados localmente.

## Limitaciones conocidas

- No hay KV cache: cada token generado vuelve a calcular el contexto completo.
- El sampling descarga logits al host; no es una ruta de generación
  completamente residente en GPU.
- No hay precisión mixta FP16/BF16; el backend trabaja en FP32.
- El rollback restaura el último checkpoint de disco; no mantiene un snapshot
  alternativo completo en memoria.
- La CI host no puede certificar ejecución de kernels en una GPU NVIDIA física.

## Pruebas recomendadas en una máquina con GPU

```bash
nvidia-smi
cargo test --release --all-targets --all-features --locked
cargo build --release --features cuda --bins
```

Después ejecuta el ejemplo de entrenamiento con `--device cuda` y observa
`nvidia-smi -l 1` para comprobar actividad y memoria de GPU. La compilación
exitosa por sí sola no demuestra que el entrenamiento haya utilizado CUDA.
