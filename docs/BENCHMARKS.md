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

## Resultados

| Ruta | Tokens/s | Tiempo (192 tokens) |
|---|---:|---:|
| CPU con KV cache | 752.0 | 255 ms |
| CPU recomputando el contexto | 16.3 | 11.77 s |
| CUDA con KV cache y sampling GPU | 24.6 | 7.82 s |
| CUDA decode sin sampling (32 pasos) | 29.3 | 1.09 s |

El KV cache multiplica por ~46 la generación CPU frente a recalcular todo el
contexto en esta configuración.

## Aviso sobre la medición CUDA

La medición se ejecutó con otro proceso (`llama-server`) ocupando ~5.8 GB de
VRAM y con el reloj SM bloqueado a 210 MHz durante la prueba. Los números CUDA
no representan el rendimiento limpio de la RTX 4060 y sirven solo como cota
inferior en ese estado del sistema. La GPU compartida también provoca que los
tests CUDA en paralelo puedan fallar con `cuCtxCreate_v2` por falta de memoria;
la suite CUDA debe ejecutarse con `--test-threads=1` en ese entorno.

Para una medición representativa hay que liberar la GPU y repetir el comando
sin otros procesos de cómputo:

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
cargo run --release --example inference_bench --all-features
```

## Interpretación

- El modelo es pequeño (≈3.2 M parámetros). En este régimen, el coste por
  token de CUDA (lanzamientos de kernel y sincronización del ID) pesa más que
  el cómputo, por lo que la CPU puede ser más rápida.
- La ventaja de CUDA aparece con modelos y batches mayores, donde el cómputo
  domina el overhead; este repositorio no afirma esa ventaja sin medirla en una
  GPU libre.
- El sampling en GPU evita descargar `vocab` floats por token. Con `top-k > 0`
  el kernel recorre el vocabulario `k` veces; el límite actual es `k <= 1024`.
