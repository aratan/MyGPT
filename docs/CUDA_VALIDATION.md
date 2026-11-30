# Validación CUDA en NVIDIA

Este documento separa lo que demuestra GitHub Actions de lo que debe probarse
en una GPU física.

## 1. Qué valida cada entorno

| Entorno | Qué demuestra | Qué no demuestra |
|---|---|---|
| GitHub Actions `ubuntu-latest` | Formato, Clippy, tests host y compilación con `--all-features` | Ejecución física de kernels NVIDIA |
| Linux con driver NVIDIA | Descubrimiento del dispositivo, carga de Driver API/NVRTC/cuBLAS y tests CUDA que se ejecuten | Rendimiento representativo si no es la RTX objetivo |
| RTX 4060 8 GB | Paridad numérica, estabilidad y rendimiento de ese hardware | Generalización a otras GPU |

Los tests CUDA que detectan que no hay dispositivo pueden terminar sin error
porque retornan antes de ejecutar el kernel. Por eso un CI verde en runner sin
GPU no es una validación física del backend.

## 2. Estado funcional que debe probarse

- Entrenamiento FP32: forward, backward, clipping y AdamW residentes en VRAM.
- Entrenamiento BF16 (PR #34, aún draft): GEMM BF16 en proyecciones lineales,
  acumulación/salida FP32, maestros FP32, gradientes FP32 y momentos AdamW FP32.
  Las activaciones y la cinta de backward siguen en FP32; las copias BF16
  incrementan la VRAM y no constituyen una técnica de ahorro de memoria.
- Inferencia incremental: KV cache CPU/CUDA por capa.
- Sampling: penalización, temperatura y top-k en GPU; se descarga solo el ID.
- TTC: profundidad recurrente CPU/CUDA y gradient checkpointing CUDA para
  ciclos múltiples.
- Persistencia: modelo + AdamW + estado del DataLoader se publican juntos en
  un bundle `<model>.ckpt` con un único `rename` atómico; los ficheros
  separados se escriben después como espejo de compatibilidad y la reanudación
  prefiere el bundle.

## 3. Pruebas en Arch Linux

Requisitos: driver NVIDIA operativo, GPU visible por `nvidia-smi`, bibliotecas
CUDA Driver API, NVRTC y cuBLAS accesibles, Rust estable y Cargo.

```bash
nvidia-smi
rustc --version
cargo --version
cargo fmt --all -- --check
cargo clippy --all-targets --all-features --locked
cargo test --all-targets --all-features --locked -- --test-threads=1
cargo build --release --all-features --locked
```

La suite CUDA se recomienda secuencial en equipos con VRAM compartida para
evitar fallos de creación de contexto por falta de memoria.

## 4. Validación registrada en la PR #19

La PR registra resultados en una NVIDIA RTX 4060 Laptop, sm_89, driver 13.5:

- Paridad de logits forward CPU/CUDA: máximo registrado `1e-6`.
- Paridad de gradientes del bloque y GPT frente a CPU: inferior a `2e-4`.
- Paso AdamW GPU frente a CPU: diferencia máxima de parámetros inferior a
  `2e-5`.
- Diferencia de entropía CPU/CUDA inferior a `1e-4`.
- Entrenamiento GPU de 30 pasos con descenso de pérdida superior al 10 %.
- Entrenamiento CUDA con checkpoints y reanudación conservando el contador de
  AdamW.
- Inferencia greedy CUDA idéntica a CPU en el test de humo.
- BF16 de inferencia comparado con FP32: diferencia máxima de logits inferior
  a `0.1` en la prueba descrita en [MIXED-PRECISION.md](MIXED-PRECISION.md).

### Medición local sobre el pipeline streaming (2026-11-29)

Commit `b46966a`, RTX 4060 Laptop 8188 MiB, driver 620.73.04. Esta ejecución
sí usó la GPU: el log imprime `Dispositivo: CUDA` y el proceso reservó VRAM.

- Caché construida desde un recorte determinista de 64 MiB de train (158 937
  registros, 78,21 MiB) y el valid oficial completo (45 969 registros,
  22,62 MiB).
- 30 pasos CUDA con modelo de 673 024 parámetros: ~20 400 tokens/s, loss
  6,9370 → 6,4727, validation 6,9412 → 6,4666.
- Pico de RSS del proceso: 523,8 MiB; pico de VRAM total: 469 MiB (incluye
  ~315 MiB de escritorio).
- Reanudación de 10 pasos con estado de datos v3: AdamW 30 → 40 y validation
  desde exactamente 6,466586, sin reiniciar el muestreo.
- Checkpoint transaccional probado en CPU y CUDA: se guardó el bundle, se
  borraron modelo/AdamW/estado separados y la reanudación funcionó solo con
  `<model>.ckpt` (AdamW 1 → 2 en la prueba CUDA de humo).
- `cargo test --all-features -- --test-threads=1`: 47 tests unitarios
  (incluidos los módulos CUDA), 21 de integración, 4 de splits, 1 de gradientes
  y 11 de streaming, todos correctos. Los tests CUDA pueden salir sin ejecutar
  si no hay dispositivo; la prueba física de esta tanda es el entrenamiento CLI
  con `--device cuda`.

Los detalles y límites están en [STREAMING-RESULTS.md](STREAMING-RESULTS.md).
La caché se construye en CPU; esta medición no convierte la preparación del
corpus en un benchmark GPU.

Los resultados TinyStories de `docs/DATASET-TINYSTORIES.md` son una prueba
funcional con el archivo `TinyStories-valid.txt` usado como corpus completo y
dividido de nuevo por el proyecto. No equivalen a un benchmark oficial con los
splits train/validation originales independientes.

## 5. Validación física pendiente de BF16 (PR #34)

La prueba automatizada principal compara forward, backward, loss y gradientes
BF16 contra FP32 y debe ejecutarse en la GPU objetivo. En CI sin dispositivo,
el test imprime `SKIP CUDA BF16 regression test` y termina correctamente; eso
no cuenta como ejecución válida.

En la RTX 4060, desde la raíz del repositorio y con la rama de la PR #34
actualizada, ejecutar:

```bash
cargo test --features cuda cuda_bf16_forward_and_backward_match_fp32_within_tolerance_when_cuda_is_available -- --nocapture
```

El resultado válido debe incluir
`RUN CUDA BF16 regression test on device 0`, no `SKIP`.

Después de esa prueba se debe ejecutar un entrenamiento BF16 controlado con
salidas nuevas y no destructivas, y comparar con FP32 usando la misma
configuración y semilla. Registrar como mínimo: commit, GPU/driver, loss de
entrenamiento y validación, tokens/s, pico VRAM del proceso, estabilidad
(numéricos finitos) y restauración desde checkpoint. No afirmar una mejora de
rendimiento antes de tener esas mediciones.

## 6. Registro de una nueva medición

Anotar modelo y VRAM total, driver, sistema operativo, Rust, commit probado,
resultado de tests CUDA ejecutados (no solo omitidos), longitud de prompt,
tokens generados, latencia por token, tokens/s y pico de VRAM. Registrar
procesos concurrentes y frecuencia/reloj de GPU.

No comparar ejecuciones con distinta contención de GPU como si la diferencia
fuera una mejora del código. No publicar como benchmark CUDA una ejecución
hecha en CPU o en la que los tests físicos fueron omitidos.
