# Muon + AdamW híbrido en MyGPT

**Estado:** implementación CPU integrada en `gpt_train`, persistencia transaccional y reanudación exacta verificadas por CI. MuonAdamW es una opción explícita; AdamW sigue siendo el optimizador predeterminado porque el benchmark sintético muestra una penalización de tiempo CPU.

## Reparto de parámetros

- **Muon:** matrices 2D internas de bloques Transformer seleccionadas por nombre: proyección de salida de atención y proyecciones MLP (`gate/up/down` para SwiGLU o `fc1/fc2` para legacy).
- **AdamW:** embeddings, LayerNorm, proyecciones Q/K/V, cabeza de vocabulario y parámetros no asignados a Muon.
- La máscara de AdamW impide que una matriz reciba ambos updates.
- La partición es disjunta y se valida contra identidad/nombre/forma del parámetro; no depende solo del índice.

## CLI CPU

```bash
# AdamW histórico
gpt_train --optimizer-type adamw ...

# Híbrido CPU
gpt_train --optimizer-type muon-adamw \
  --muon-lr 0.02 \
  --muon-momentum 0.95 \
  --muon-ns-steps 5 ...
``

- `--optimizer-type`: `adamw` o `muon-adamw`.
- `--muon-lr`: learning rate del grupo Muon.
- `--muon-momentum`: momentum/Nesterov del grupo Muon.
- `--muon-ns-steps`: iteraciones Newton–Schulz.
- En reanudación, el bundle determina automáticamente el tipo de optimizador. Si se indica explícitamente `--optimizer-type`, debe coincidir con el checkpoint.
- Un `--lr` explícito en reanudación escala proporcionalmente los learning rates AdamW y Muon. Los overrides de momentum/iteraciones Muon durante resume se rechazan para evitar cambios silenciosos de configuración.
- CUDA rechaza MuonAdamW hasta completar issue #39; no hay fallback silencioso a AdamW.

## Estado y memoria

- AdamW guarda primer y segundo momento para sus parámetros activos.
- Muon guarda un buffer de momentum por matriz asignada, aplica Nesterov opcional y ortogonalización Newton–Schulz.
- En el fixture GQA+SwiGLU de CI: estado serializado AdamW **1,486,576 B**, MuonAdamW **1,028,202 B**, aproximadamente **30.8% menos payload**.
- El benchmark sintético CPU midió Muon entre ~2.35× y ~2.45× más lento por paso que AdamW en el runner GitHub. Por eso Muon permanece opt-in hasta medir convergencia/calidad sobre corpus real.
- No se reduce memoria de pesos, gradientes ni activaciones. La ortogonalización usa matrices temporales y puede elevar la memoria pico de un paso.
- El tamaño serializado no equivale a RSS/VRAM pico. No publicar ahorro global de memoria sin medir allocator/process peak y scratch temporal.

## Checkpoints y recuperación

- AdamW serializa con identificadores de parámetros y formas; mantiene lectura de sus formatos históricos.
- MuonAdamW serializa estado AdamW + momentum Muon, con validación de dimensiones/asignación.
- El bundle transaccional almacena el payload completo del optimizador y lo identifica por magic (`MINIADAM` / `MINIMUON`) dentro de la sección protegida por checksum.
- Al reanudar, el CLI detecta el tipo y restaura el estado completo. No permite recuperar Muon desde un espejo AdamW-only.
- El rollback restaura el tipo/estado guardado y ajusta ambos learning rates proporcionalmente.

## Validación CI

- Test CLI real: entrena un paso GQA+SwiGLU/MuonAdamW, guarda el bundle, termina el proceso, reanuda y ejecuta otro paso.
- Test de equivalencia exacta: el resultado de dos pasos continuos coincide byte a byte con un paso + reinicio + reanudación en pesos, payload completo del optimizador y estado DataLoader.
- CI #403: Clippy, tests, build Release y benchmark pasaron. En el fixture sintético: AdamW 58.785 ms/paso; MuonAdamW 144.241 ms/paso. La variación entre runners es significativa; no interpretar estos números como rendimiento local.
- El movimiento de loss del lote sintético no es evidencia de calidad ni de convergencia.

## Secuencia pendiente

1. Benchmark de entrenamiento en corpus real, con calidad/perplexity y presupuesto reproducible.
2. Medir RSS/allocator peak, activaciones y scratch Newton–Schulz en perfiles pequeños y medianos.
3. Portar Muon a CUDA reutilizando runtime/kernels existentes, como parte de issue #39, y verificar paridad CPU/CUDA en CI.
4. Validación física RTX 4060 en último lugar (issue #2).
