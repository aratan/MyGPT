# Backend CUDA y entrenamiento GPU

Estado: backend experimental integrado en la PR #19. La CI estándar se ejecuta
en runners host sin GPU NVIDIA garantizada; sus resultados no sustituyen las
pruebas físicas en una GPU compatible.

## Arquitectura actual

El backend Rust carga dinámicamente CUDA Driver API, NVRTC y cuBLAS. Los kernels
CUDA se compilan en runtime; no se necesita `nvcc`, `build.rs` ni CMake para
compilar el proyecto.

La ruta de entrenamiento CUDA conserva en VRAM pesos, activaciones, gradientes
y los dos momentos de AdamW. El backward cubre proyecciones lineales, GELU,
LayerNorm, atención causal, cross-entropy con máscara y embeddings. El
`CudaOptimizerState` aplica clipping global y AdamW sobre los buffers del
modelo. Las transferencias host/device se reservan para importar pesos,
exportar checkpoints y operaciones explícitas de interoperabilidad.

La ruta de inferencia está más optimizada que la guía histórica anterior:

- KV cache CPU/CUDA por capa: el prompt se procesa una vez y cada paso calcula
  solo el token nuevo.
- Sampling CUDA: penalización por repetición, temperatura y top-k se ejecutan
  en GPU; solo vuelve a host el ID del token.
- BF16 para inferencia y entrenamiento CUDA (`--dtype bf16`): los GEMM usan
  operandos BF16 y acumulación/salida FP32. Pesos maestros, activaciones del
  tape, gradientes, LayerNorm, atención, loss y AdamW siguen en FP32.
- AdamW actualiza los pesos maestros y refresca las copias BF16 en VRAM. Los
  checkpoints solo guardan maestros/momentos FP32; las copias se reconstruyen.
- BF16 no usa loss scaling FP16; los controles de NaN/Inf siguen activos.
- FP16 no está implementado.

## Compilación y selección de dispositivo

```bash
cargo build --release --features cuda --bins --locked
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

Entrenamiento mixto BF16 (solo CUDA):

```bash
./target/release/gpt_train \
  --corpus data/conversations.txt \
  --tokenizer artifacts/tokenizer.bpe \
  --device cuda --dtype bf16 \
  --steps 20 --batch-size 2 --context-length 64 \
  --output-model artifacts/model_bf16.bin
```

El modo no forma parte del checkpoint: indica `--dtype bf16` también al
reanudar si quieres continuar con esa ruta. Sin la opción se usa FP32.

Inferencia:

```bash
./target/release/gpt_chat \
  --model artifacts/model.bin \
  --tokenizer artifacts/tokenizer.bpe \
  --device cuda --dtype bf16 \
  --mode chat --prompt "Hola" --max-tokens 32
```

- `--device auto`: selecciona CUDA si el binario incluye `--features cuda`
  y hay un dispositivo disponible; en otro caso usa CPU.
- `--device cpu`: fuerza CPU.
- `--device cuda`: exige CUDA y falla explícitamente si no está disponible;
  nunca cambia silenciosamente a CPU.

## Entrenamiento, checkpoints y reanudación

El backward CUDA cubre proyecciones lineales (cuBLAS transpuesto), GELU,
LayerNorm, atención causal, cross-entropy con máscara y scatter-add de
embeddings. Los gradientes se acumulan en buffers del dispositivo.

`CudaOptimizerState` mantiene AdamW en VRAM, calcula la norma global y aplica
gradient clipping. Los checkpoints exportan pesos y momentos del optimizador;
la reanudación restaura el contador de pasos de AdamW.

**Persistencia actual:** el bundle `<modelo>.ckpt` es la fuente de verdad y
contiene modelo, AdamW y estado del DataLoader en una generación transaccional.
La cabecera versionada registra tamaños y SHA-256 por sección; la publicación
se hace mediante escritura temporal y rename atómico. La carga valida y procesa
las secciones sin duplicar el bundle completo en RAM. Los archivos separados
de modelo/AdamW/estado se mantienen como espejos de compatibilidad, no como
fuente de verdad. Si el bundle existe, no mezcles esos espejos con generaciones
distintas.

El estado del loader usa `TrainingState` v4: en memoria incluye SHA-256 de
train, validation y tokenizer; streaming conserva su `CacheIdentity`. Los
estados legacy v1-v3 siguen siendo legibles, pero sin fingerprint de memoria
reinician el muestreo en lugar de restaurar cursores que podrían pertenecer a
otro contenido.

El monitor compartido CPU/CUDA observa pérdida, norma de gradientes, validación
y entropía. Puede omitir pasos anómalos, restaurar el último checkpoint escrito
en disco reduciendo el learning rate, detenerse por early stopping o abortar
ante anomalías repetidas. La validación y la entropía se comprueban según
`--eval-every`; los checkpoints periódicos dependen de `--save-every`.

Detalles: [TRAINING-MONITOR.md](TRAINING-MONITOR.md) y
[MEMORY-8GB.md](MEMORY-8GB.md).

## Validación registrada

La PR #19 registra pruebas físicas en una NVIDIA RTX 4060 Laptop (sm_89,
driver 13.5), incluyendo:

- Paridad de gradientes CPU/CUDA inferior a `2e-4`.
- Diferencia de actualización AdamW CPU/CUDA inferior a `2e-5`.
- Diferencia de entropía CUDA/CPU inferior a `1e-4`.
- Entrenamiento CUDA de prueba con evaluación, checkpoints y reanudación
  conservando el paso de AdamW.
- Generación greedy CUDA idéntica a la referencia CPU.
- Paridad de logits BF16/FP32 en inferencia dentro de la tolerancia documentada
  en [MIXED-PRECISION.md](MIXED-PRECISION.md).
- Tests GPU-condicionales de backward BF16, error relativo global de gradientes
  y refresco de copias BF16 tras AdamW; la ejecución física de entrenamiento
  BF16 aún debe medirse en el equipo objetivo.

Estas cifras describen la validación registrada en la PR, no una garantía para
otros drivers o equipos. Vuelve a ejecutar las pruebas en tu instalación.

## Limitaciones pendientes

- Validación física y benchmark de entrenamiento BF16 en la RTX 4060 objetivo:
  pendientes. Los tests condicionales no se ejecutan en CI host sin GPU.
- FP16: no implementado.
- AdamW 8-bit: no implementado.
- Offload de momentos del optimizador a RAM durante el paso: no implementado.
- El checkpoint transaccional está implementado: modelo, AdamW y estado del
  DataLoader se publican juntos en `<modelo>.ckpt` con SHA-256 por sección, y
  los ficheros separados quedan como espejo de compatibilidad.
- La CI host no certifica ejecución física de kernels ni rendimiento en GPU.

## Pruebas recomendadas en una máquina con GPU

```bash
nvidia-smi
# El chequeo rustfmt global aún falla por formato previo en archivos ajenos;
# no reformatar el repositorio completo como parte de una validación CUDA.
cargo clippy --all-targets --all-features --locked
cargo test --release --all-targets --all-features --locked -- --test-threads=1
cargo build --release --features cuda --bins --locked
```

Ejecuta después un entrenamiento pequeño con `--device cuda` y observa
`nvidia-smi -l 1`. La compilación exitosa o un test omitido por ausencia de
GPU no demuestran que se haya ejecutado CUDA.
