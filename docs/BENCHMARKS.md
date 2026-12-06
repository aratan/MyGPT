# Benchmarks de inferencia CPU frente a CUDA

Medición reproducible con `examples/inference_bench.rs`:

```bash
cargo run --release --example inference_bench --all-features
```

## Configuración medida

| Parámetro | Valor |
|---|---|
| Modelo | `vocab=1024`, `d_model=256`, 8 cabezales, 6 capas, MLP 512, `max_seq_len=256` |
| Prompt | 96 tokens |
| Generación | 96 tokens, greedy |
| Repeticiones | 2 (más un calentamiento descartado) |
| CPU | Rust release, LTO, FP32 |
| GPU | NVIDIA GeForce RTX 4060 Laptop (sm_89), driver 13.5 |
| Sampling | GPU (penalización, temperatura y top-k en VRAM); solo se descarga el ID |

## Resultados históricos

Los valores de esta tabla pertenecen a la ejecución registrada antes de ampliar
el protocolo de decode CUDA. No deben atribuirse a la nueva repetición del
benchmark hasta volver a ejecutar el ejemplo.


| Ruta | Tokens/s | Tiempo (192 tokens) |
|---|---:|---:|
| CPU con KV cache | 642.5 | 299 ms |
| CPU recomputando el contexto | 15.3 | 12.55 s |
| CUDA FP32 con KV cache y sampling GPU | 23.7 | 8.09 s |
| CUDA FP32 decode sin sampling (32 pasos) | 25.0 | 1.28 s |
| CUDA BF16 con KV cache y sampling GPU | 24.2 | 7.92 s |
| CUDA BF16 decode sin sampling (32 pasos) | 30.5 | 1.05 s |

El KV cache multiplica por ~42 la generación CPU frente a recalcular todo el
contexto en esta configuración. BF16 mejora el decode puro ~22 % en esta
medición, pero la generación completa queda limitada por el resto de kernels
FP32 y por la contención de la GPU.

Las cifras varían entre ejecuciones (se han observado 640–1010 tok/s en CPU y
23–29 tok/s en CUDA FP32) porque la GPU está compartida. No se deben comparar
runs distintos como si fueran una mejora del código.

## Medición con GPU libre (2026-11-29)

Commit `b46966a`, RTX 4060 Laptop, driver 620.73.04. Antes y durante la prueba
no había procesos de cómputo en la GPU (`nvidia-smi --query-compute-apps`),
salvo el compositor y Chrome (~86 MiB). El monitor registró pico de 2520 MHz,
100 % de utilización y 593 MiB de VRAM. `cargo build --release --features cuda
--example inference_bench`; una sola ejecución.

| Ruta | Tokens/s | Tiempo |
|---|---:|---:|
| CPU con KV cache | 679,8 | 282 ms (192 tokens) |
| CPU recomputando el contexto | 16,1 | 11,90 s (192 tokens) |
| CUDA FP32 decode sin sampling | 34,1 | 2,81 s (96 tokens, 3 repeticiones) |
| CUDA FP32 con KV cache y sampling GPU | 26,5 | 7,25 s (192 tokens) |
| CUDA BF16 decode sin sampling | 34,0 | 2,82 s (96 tokens, 3 repeticiones) |
| CUDA BF16 con KV cache y sampling GPU | 26,5 | 7,25 s (192 tokens) |

El decode puro sube de ~25–30 a ~34 tok/s respecto a las mediciones con la GPU
ocupada, pero sigue por debajo de la CPU. La causa no era solo la contención:
en este modelo de ~3,75 M parámetros el coste por token (lanzamientos de kernel,
sincronización del ID y sampling) domina al cómputo. BF16 no mejora el decode
en esta ejecución (34,0 frente a 34,1 tok/s), así que no se atribuye ventaja a
la precisión reducida.

La generación con KV cache (26,5 tok/s) incluye prefill de 96 tokens y sampling
GPU por token; no es comparable directamente con el decode sin sampling.

### Fusión `add + LayerNorm`

El decode cacheado usa un kernel que suma el residual y aplica LayerNorm por
fila en un solo lanzamiento (`add_layer_norm_rows_f32`), en lugar de un kernel
de suma seguido de otro de LayerNorm. La comparación alternada contra el binario
anterior, en el mismo estado de GPU compartida, no mostró mejora medible:

| Versión | FP32 decode | BF16 decode |
|---|---:|---:|
| Antes | 27,9–29,0 tok/s | 31,9–32,4 tok/s |
| Con fusión | 27,9–28,0 tok/s | 31,9–32,2 tok/s |

La fusión elimina 6 lanzamientos por token, pero con el reloj SM a 210 MHz y
~6,3 GB ocupados el coste dominante no son esos lanzamientos. Se mantiene por
corrección y para volver a medirla con la GPU libre; no se atribuye una mejora
que no se ha observado.

## Aviso sobre la medición CUDA

La tabla histórica se ejecutó con otro proceso (`llama-server`) ocupando ~5.8 GB
de VRAM y con el reloj SM bloqueado a 210 MHz durante la prueba. Esos números no
representan el rendimiento limpio de la RTX 4060 y sirven solo como cota
inferior en ese estado del sistema. La medición del 29-11-2026 sí se hizo con la
GPU libre y el reloj boosting a 2520 MHz. La GPU compartida también provoca que los
tests CUDA en paralelo puedan fallar con `cuCtxCreate_v2` por falta de memoria;
la suite CUDA debe ejecutarse con `--test-threads=1` en ese entorno.

El ejemplo actual calienta kernels y allocator con 8 tokens, repite tres veces
el prefill y 32 tokens de decode por precisión, y sincroniza CUDA antes y después
de cada intervalo para incluir todo el trabajo encolado. Los valores históricos
de la tabla requieren repetirse con este protocolo antes de compararlos. Para una
medición representativa hay que liberar la GPU y repetir el comando sin otros
procesos de cómputo:

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
cargo run --release --example inference_bench --all-features
```

## Interpretación

- El modelo es pequeño (≈3,75 M parámetros). En este régimen, el coste por
  token de CUDA (lanzamientos de kernel y sincronización del ID) pesa más que
  el cómputo, por lo que la CPU puede ser más rápida.
- La ventaja de CUDA aparece con modelos y batches mayores, donde el cómputo
  domina el overhead; este repositorio no afirma esa ventaja sin medirla en una
  GPU libre.
- El sampling en GPU evita descargar `vocab` floats por token. Con `top-k > 0`
  el kernel recorre el vocabulario `k` veces; el límite actual es `k <= 1024`.
