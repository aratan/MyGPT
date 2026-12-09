# Estado de decisión de arquitectura de atención

**Estado:** decisión histórica GDN + QSA no recuperada todavía. No cambiar defaults ni sustituirla por GQA sin evidencia.

## Estado comprobado del repositorio

- La arquitectura legacy implementa MHA + MLP GELU.
- La rama feature/gqa-swiglu-transformer incorpora primitivas CPU GQA/MQA y SwiGLU, más una ruta de bloque/GPT CPU.
- La issue #39 decidió GQA como evolución incremental y MQA como caso límite (num_kv_heads = 1). Esa issue excluye explícitamente RoPE, RMSNorm y MLA de ese incremento.
- No se han encontrado referencias a GDN, Gated DeltaNet o QSA en el código indexado ni en las issues/PR abiertas revisadas.
- La documentación Prelude/Core/Coda (PR #38 / issue #37) menciona GQA como fuera del primer incremento; no contiene una especificación GDN+QSA.

## Lo que no se debe inferir

- GDN y GQA no son sinónimos ni variantes equivalentes: uno designa una familia de atención recurrente/lineal con mecanismo gated-delta; el otro comparte cabezas KV entre cabezas query.
- QSA no está expandido ni definido en el repositorio. No asumir qué algoritmo representa.
- La implementación GQA actual no demuestra que sea la arquitectura final prevista anteriormente.

## Gate para cerrar la decisión

1. Recuperar la nota, conversación, commit, issue o documento original que define GDN + QSA.
2. Registrar el significado exacto de QSA, ecuaciones, estado recurrente, causalidad, máscaras, complejidad y requisitos de caché.
3. Comparar contra GQA/MQA y atención legacy en CPU con el mismo modelo, longitud, batch y dataset.
4. Implementar una única ruta canónica reutilizable por forward, backward, caché, trazas, checkpoint y CUDA.
5. No cambiar el default ni cerrar la issue de arquitectura hasta superar pruebas numéricas, memoria y calidad.

## Estado de integración

GQA/SwiGLU sigue siendo un incremento experimental independiente. La integración de CLI, serialización, bundle reanudable, trazas y CUDA está pendiente según GQA-SWIGLU-INTEGRATION.md. La validación física RTX 4060 permanece para el final en issue #2.
