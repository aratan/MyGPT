# Estado de decisión de arquitectura de atención

**Estado:** la decisión explícita actual para el modelo nuevo es GQA/MQA + SwiGLU (solicitud del usuario del 09-12-2026; CPU integrada en PR #40). La nota histórica GDN + QSA sigue sin especificación verificable y no se mezcla con esta ruta.

## Estado comprobado del repositorio

- La arquitectura legacy implementa MHA + MLP GELU.
- PR #40 está squash-mergeada en `feature/looped-transformer-architecture` (commit `ac88fca`): GPT CPU GQA/MQA + SwiGLU, backward, caché KV, checkpoint v3, CLI, MuonAdamW opt-in, trazas y reanudación exacta.
- `gpt_train` usa GQA+SwiGLU como default para modelos nuevos; `--architecture legacy` y checkpoints antiguos mantienen MHA+GELU.
- La issue #39 decidió GQA como evolución incremental y MQA como caso límite (num_kv_heads = 1). Esa issue excluye explícitamente RoPE, RMSNorm y MLA de ese incremento.
- No se han encontrado referencias a GDN, Gated DeltaNet o QSA en el código indexado ni en las issues/PR abiertas revisadas.
- La documentación Prelude/Core/Coda (PR #38 / issue #37) menciona GQA como fuera del primer incremento; no contiene una especificación GDN+QSA.

## Lo que no se debe inferir

- GDN y GQA no son sinónimos ni variantes equivalentes: uno designa una familia de atención recurrente/lineal con mecanismo gated-delta; el otro comparte cabezas KV entre cabezas query.
- QSA no está expandido ni definido en el repositorio. No asumir qué algoritmo representa.
- La implementación GQA/MQA es la decisión explícita para el incremento actual; no demuestra que GDN+QSA fuera el diseño histórico.

## Gate para cerrar la decisión

1. Si se retoma GDN+QSA, recuperar la fuente original y definir QSA, ecuaciones, estado recurrente, causalidad, máscaras, complejidad y caché.
2. Comparar GDN+QSA contra GQA/MQA en el mismo modelo, longitud, batch y dataset.
3. Mantener la decisión GQA/MQA actual hasta que exista una especificación y evidencia que justifiquen sustituirla.

## Estado de integración

GQA/SwiGLU CPU ya está integrada y reanudable. CUDA GQA/SwiGLU y Muon siguen pendientes en issue #39; el código los rechaza explícitamente para evitar fallback MHA/GELU. La validación física RTX 4060 permanece para el final en issue #2.
