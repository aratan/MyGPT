# Validación CUDA en NVIDIA

Este documento separa lo que demuestra GitHub Actions de lo que debe probarse en una GPU real.

## 1. Qué valida cada entorno

| Entorno | Qué demuestra | Qué no demuestra |
|---|---|---|
| GitHub Actions `ubuntu-latest` | Formato, Clippy, tests host y compilación con `--all-features` | Ejecución de kernels en una GPU NVIDIA |
| Linux con driver NVIDIA | Descubrimiento del dispositivo, carga de Driver API/NVRTC/cuBLAS y tests CUDA disponibles | Rendimiento representativo si no es la RTX objetivo |
| RTX 4060 8 GB | Paridad numérica, estabilidad y rendimiento del hardware objetivo | Generalización a otras GPU |

Los tests que necesitan CUDA detectan si el runtime/dispositivo está disponible. Que terminen sin error en un runner sin GPU no debe interpretarse como una prueba física del backend.

## 2. Requisitos en Arch Linux

- Driver NVIDIA instalado y operativo.
- GPU visible mediante `nvidia-smi`.
- Bibliotecas del driver, NVRTC y cuBLAS accesibles por el cargador dinámico.
- Rust estable y Cargo.

El backend carga dinámicamente CUDA Driver API, NVRTC y cuBLAS. No necesita `nvcc`, CUDA Toolkit completo, CMake ni `build.rs` para compilar el proyecto; sí necesita las bibliotecas de runtime correspondientes al ejecutar.

Comprobaciones iniciales:

```bash
nvidia-smi
rustc --version
cargo --version
```

## 3. Compilar y ejecutar pruebas

Desde la raíz del repositorio:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --all-features --locked
cargo test --all-targets --all-features --locked
cargo build --release --all-features --locked
```

Para registrar el resultado:

```bash
nvidia-smi
cargo test --all-targets --all-features --locked -- --nocapture
```

Si una prueba CUDA indica que no hay dispositivo o se omite, revisar primero el driver y las bibliotecas dinámicas. No atribuir ese resultado a una validación de kernels.

## 4. Estado funcional actual

- `CudaTransformerBlock`: importa parámetros de un bloque CPU y ejecuta LayerNorm, atención causal multi-cabeza, residuales y MLP/GELU en CUDA.
- `CudaGPT::from_cpu`: copia embeddings, bloques, normalización final y proyección de salida a VRAM.
- `CudaGPT::forward`: devuelve logits del GPT completo en un tensor CUDA.
- `CudaGPT::generate`: reutiliza la configuración de sampling del proyecto, pero descarga logits a CPU en cada paso y vuelve a calcular el contexto completo.
- `CudaGPT::backward`: cinta de activaciones en VRAM, cross-entropy con máscara y gradientes residentes por parámetro.
- `CudaOptimizerState`: momentos AdamW en VRAM, norma global y recorte de gradientes; `copy_parameters_to_cpu` exporta el checkpoint.

### Test-time compute

- `cuda_test_time_cycles_match_cpu_when_cuda_is_available`: con 2 ciclos extra,
  CPU y CUDA ejecutan 3 pasadas y sus logits difieren menos de `2e-4`.
- La parada adaptativa corta en el mismo ciclo en ambos dispositivos.
- `gpt_chat --ttc-cycles 2` produce la misma secuencia en CPU y CUDA.

## KV cache, best-of-N y entrenamiento recurrente

- `cuda_kv_cache_matches_cpu_incremental_when_cuda_is_available`: prefill y
  decodificación token a token coinciden con CPU (< `2e-4`).
- `cuda_recurrent_backward_matches_cpu_when_cuda_is_available`: con 3 ciclos y
  gradient checkpointing, pérdida y todos los gradientes coinciden con CPU
  (< `5e-4`).
- `best-of-n` puntuado en CPU devuelve el mismo candidato en CPU y CUDA con el
  mismo checkpoint y semilla.

## Resultados medidos (RTX 4060 Laptop, sm_89, driver 13.5)

- Paridad de logits forward CPU/CUDA: máximo `1e-6`; `cargo test --all-features cuda` completo en verde.
- Paridad de gradientes del bloque y del GPT completo frente a CPU: por debajo de `2e-4`.
- Paso AdamW GPU frente a `AdamW` CPU: diferencia máxima de parámetros por debajo de `2e-5`.
- Entrenamiento GPU de 30 pasos: la pérdida desciende más del 10 % y `step_count` avanza correctamente.
- Inferencia con `artifacts/model.bin`: logits máximos `1.073e-6` de diferencia y generación greedy idéntica a CPU.
- Entrenamiento con `data/synthetic.txt` (vocab 512, dim 64, 2 capas, contexto 32, batch 2): pérdida `6.26 → 5.07` en 20 pasos, ~13 000 tokens/s por paso tras el calentamiento.

La generación actual todavía no dispone de KV cache ni sampling residente en GPU.

Validación del CLI en la misma RTX 4060 Laptop (modelo de 2 capas, dim 64, contexto 32, batch 2):

- `gpt_train --device cuda`: 4 pasos con evaluación y checkpoints; pérdida `6.25 → 6.11`, entropía softmax `6.23` nats, AdamW total 4.
- Reanudación `--resume ... --device cuda`: importa los momentos AdamW (paso 4) y continúa en el paso 5 con pérdida `5.86`.
- `gpt_chat --device cuda --prompt ...`: generación GPU idéntica a la ruta CPU.
- `--device auto` selecciona CUDA en esta máquina; `--device cuda` sin `--features cuda` devuelve un error explícito.
- Monitor: con `--lr 2.0 --grad-limit 1000 --save-every 1` se observaron rollbacks al checkpoint y aborto tras superar `--max-rollbacks`; con la configuración normal no se activó ningún falso positivo en 4 pasos.

## 5. Datos que deben registrarse en la prueba RTX 4060

Anotar junto al resultado:

- Modelo exacto de GPU y versión del driver.
- Versiones de Rust y sistema operativo.
- Resultado de cada comando anterior.
- Resultado de tests de paridad CPU/CUDA.
- Longitud de prompt, tokens generados, latencia por token y pico de VRAM.
- Cualquier error de NVRTC, cuBLAS o Driver API.

No publicar un benchmark como rendimiento CUDA validado si la ejecución se hizo en CPU o si los tests de GPU fueron omitidos.
