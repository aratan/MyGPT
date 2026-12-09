# GQA/SwiGLU integration contract

Status: GPT-level CPU training, parameter inventory, AdamW updates, hybrid Muon+AdamW optimizer API and incremental GQA inference are present on PR #40. The command-line trainer still defaults to AdamW; selecting Muon from the training CLI, versioned GQA/SwiGLU model checkpoints, trace support and CUDA integration remain pending.

## Verified baseline

At the current PR head:

- `src/gqa.rs` contains an independent CPU GQA primitive. Its K/V projection width is `num_kv_heads * head_dim`; Q and output projections remain embedding-width.
- `src/swiglu.rs` contains an independent CPU SwiGLU primitive with trainable `gate`, `up`, and `down` matrices.
- `src/transformer.rs` now has an explicit `new_gqa_swiglu` block constructor, CPU GQA+SwiGLU forward, and a separate `forward_cached_gqa` path. Legacy constructors remain MHA+GELU. Traced forward and block serialization deliberately reject GQA/SwiGLU until their formats are versioned.
- `src/backprop.rs` now has block-level GQA+SwiGLU backward and a recurrent-gradient accumulation helper. The legacy `TransformerBlockGradients` and `GPTGradients::tensors{,_mut}` still assume ten legacy parameter tensors per block.
- `src/gpt.rs` now exposes `GPT::new_gqa_swiglu`, routes forward/backward through the block architecture, enumerates 11 tensors for GQA+SwiGLU blocks and 10 for legacy blocks, and uses compact GQA KV caches for incremental inference. The legacy checkpoint writer explicitly rejects GQA/SwiGLU until the new format is implemented.
- `src/gpt.rs` has `BLOCK_PARAMETERS = 10`; parameter enumeration, mutable access, specs, and validation rely on fixed slot indices. Loop-topology tests also refer to those indices.
- `src/adamw.rs` is tensor-list driven through GPT's parameter accessors. It now supports an active-parameter mask, so a hybrid optimizer can delegate disjoint parameter groups without applying two updates to the same tensor.
- Block serialization in `src/transformer.rs` is version 1 and stores fixed MHA/GELU tensors. GPT serialization is also versioned separately in `src/gpt.rs`.

## Required integration shape

1. Replace the current optional block-level GQA/SwiGLU paths with a canonical architecture descriptor and eliminate unused legacy tensors from new blocks. Keep the existing constructor and legacy model loading mapped to MHA + GELU.
2. Keep the shared forward contract: pre-norm, attention, residual, pre-norm, feed-forward, residual. The block-level CPU path now dispatches attention and feed-forward while sharing residual/norm logic.
3. GPT now stores architecture-specific gradients and its optimizer-facing parameter API follows the per-block architecture. Generic gradient scaling/clipping includes the architecture-specific gradient tensors.
4. GPT parameter accessors now enumerate ten legacy tensors or eleven GQA/SwiGLU tensors per block. Keep parameter names, references, gradient references and decay flags in sync as the inventory evolves.
5. Cached forward must use the matching cache type/configuration. GQA cache shape is based on KV heads, not query heads. A cache created for another architecture/configuration must fail explicitly.
6. Version block/model serialization. Legacy v1 data must load as its original MHA + GELU architecture. New formats must store architecture kind and dimensions before tensors, validate all tensor shapes and payload length, and never reinterpret old fc1/fc2 weights as SwiGLU.
7. AdamW state compatibility must be explicit. A state whose parameter inventory differs in count, order, or shape must be rejected; no silent positional remapping.
8. Update traces so GQA reports query-head attention and SwiGLU reports a documented activation summary. Existing GELU trace semantics must remain unchanged for legacy blocks.

## Acceptance gates before CUDA

- Legacy fixture: v1 model/checkpoint round-trip preserves MHA + GELU and produces the same outputs within the existing tolerance.
- New fixture: GQA (multiple KV groups) + SwiGLU model round-trip preserves architecture, dimensions, and every parameter tensor.
- Forward/backward finite checks and finite-difference checks for all architecture parameters at block level.
- A single AdamW step changes every expected trainable tensor, preserves shape, and round-trips optimizer state; incompatible state is rejected.
- Full-sequence and incremental cached outputs agree for GQA; MQA and legacy MHA remain covered.
- Looped Prelude/Core/Coda shares the same physical block parameters and accumulates gradients across repeated Core applications.
- CPU tests, Clippy, release build, and a reproducible CPU benchmark pass in CI.

## Scope guard

Do not modify the Prelude/Core/Coda topology as part of this work. Do not start CUDA integration or physical RTX 4060 validation until the CPU model, backward pass, parameter inventory, cache, and serialization gates above pass. Reuse existing linear, tensor, optimizer, normalization, and runtime components.


## Implementation log

- Added block-level GQA/MQA + SwiGLU forward and a separate compact GQA cache route.
- Added block-level architecture-aware backward and gradient accumulation for repeated block applications.
- Added tests for full/cached forward parity and finite block gradients. Primitive-level finite-difference tests remain in the GQA and SwiGLU modules.
- Added an explicit GPT validation guard: the new block architecture cannot be used through GPT until parameter enumeration, optimizer state and model serialization are migrated. This is intentional fail-closed behavior, not a claim of completed GPT integration.
- CI passed for commit `23c34a40f01344ff19881d8358e7582485543354`. Later backward/GPT changes are under CI at the current PR head; see the PR checks before treating them as validated.


## Latest GPT-level implementation

- `GPT::new_gqa_swiglu` constructs a complete GPT with GQA/MQA and SwiGLU blocks.
- GPT forward and training backward dispatch by block architecture; gradients accumulate across Prelude/Core/Coda reuse through the same block-level accumulator.
- The optimizer-facing inventory exposes 11 tensors per GQA/SwiGLU block (four LayerNorm, four attention, three SwiGLU), while legacy MHA/GELU blocks retain their 10-tensor layout.
- AdamW consumes the dynamic inventory without a separate optimizer implementation.
- GPT incremental generation now uses a per-layer cache enum and compact KV storage for GQA.
- Tests cover forward, backward, finite gradients, all-parameter AdamW updates, full-vs-incremental cache parity, and explicit refusal to serialize a new architecture using the legacy checkpoint layout.
- Remaining: versioned model/checkpoint format for GQA/SwiGLU, optimizer-state inventory fingerprinting, architecture-aware traces, and CPU benchmark coverage. CUDA remains deferred.


## Muon + AdamW hybrid optimizer

- Added `src/muon.rs` with a CPU Muon implementation using momentum, optional Nesterov, Newton–Schulz orthogonalization and shape-aware RMS scaling.
- Added `MuonAdamW`: Muon receives only 2D matrices inside Transformer blocks for attention output projection and MLP projections (legacy `fc1/fc2` or SwiGLU `gate/up/down`). Q/K/V projections, embeddings, final norm and vocabulary output remain on AdamW. This follows the conservative Qwen3-style partition: not every 2D tensor is automatically assigned to Muon.
- AdamW now accepts an active-parameter mask and persists it in state format v2; its loader remains compatible with v1 AdamW states. The hybrid checkpoint stores both AdamW moments and Muon momentum, and validates the parameter assignment and matrix dimensions on restore.
- Unit tests cover parameter routing, rectangular/square Newton–Schulz matrices, a hybrid training step and optimizer-state round-trip.
- Important limitation: this is an optimizer API, not yet wired to `gpt_train`'s `--optimizer` selection or the CUDA trainer. Existing CLI training continues to use AdamW. CPU CI must pass before integrating the CLI; CUDA remains last.
- Memory accounting: Muon retains one momentum buffer per selected matrix instead of AdamW's two moment buffers. This reduces persistent optimizer-state memory for those matrices, not model/gradient/activation memory. Newton–Schulz uses temporary matrix buffers, so peak step memory and runtime must be benchmarked before claiming an end-to-end memory reduction.


## Estado consolidado — auditoría 2026-12-09

### Implementado en esta rama

- Primitivas CPU de GQA/MQA y SwiGLU, con backward manual.
- TransformerBlock y GPT::new_gqa_swiglu pueden construir y ejecutar el bloque nuevo en CPU; el camino legacy MHA+GELU sigue disponible.
- El backward GPT despacha por tipo de bloque y acumula gradientes sobre bloques físicos compartidos por Prelude/Core/Coda.
- La generación incremental dispone de caché GQA compacta; existe test de paridad full-sequence/cached.
- El inventario diferencia bloques legacy (10 tensores) y GQA/SwiGLU (11); AdamW acepta inventario dinámico y máscara.
- MuonAdamW existe como API CPU, con routing selectivo, momentum, Nesterov opcional, Newton–Schulz y serialización propia.
- CI del commit 95d5f677a89ef0f9baa8ecb5d8877330e9dc3abe terminó en success (workflow run #339).

### Pendiente real; no marcar como integrado

1. CLI de arquitectura: gpt_train todavía construye el modelo legacy; no expone configuración GQA/MQA/SwiGLU ni persiste esas opciones.
2. CLI de optimizador: gpt_train sigue tipado directamente a AdamW. MuonAdamW aún no se selecciona mediante --optimizer ni participa en el bucle de entrenamiento.
3. Checkpoint de modelo: el formato GPT actual no serializa de forma versionada el descriptor GQA/SwiGLU y sus tensores. La ruta legacy debe seguir rechazando una arquitectura nueva; no convertirla silenciosamente.
4. Bundle de entrenamiento: el bundle transaccional contiene bytes del modelo y bytes AdamW. Falta un discriminador/versionado del optimizador híbrido para reanudar Muon+AdamW sin pérdida de estado.
5. Trazas: el forward trazado de GQA/SwiGLU todavía no está implementado.
6. CUDA GQA/SwiGLU: el backend CUDA sigue siendo legacy MHA/GELU; falta portar forward/backward, acumulación de gradientes, caché y serialización/reanudación CUDA. No habilitar el nuevo modelo en CUDA ni permitir fallback silencioso.
7. Benchmark: faltan medidas comparables de parámetros, KV cache, throughput, memoria persistente/pico y calidad con dataset y presupuesto fijos.

### Decisiones de seguridad de entrenamiento

- Hasta resolver los puntos 1–4, GQA/SwiGLU y MuonAdamW son APIs CPU experimentales, no una ruta completa de entrenamiento reanudable.
- Muon reduce el estado persistente del optimizador en las matrices asignadas (un buffer de momentum frente a dos momentos AdamW). No reduce pesos, gradientes ni activaciones; Newton–Schulz requiere temporales. No se afirma reducción de RAM/VRAM pico sin benchmark.
- El paso híbrido prepara y valida los updates Muon antes de mutar el estado; después aplica AdamW (que valida su inventario completo antes de modificarlo) y confirma las matrices Muon sin operaciones fallables. Hay un test de regresión para rechazo limpio. Sigue pendiente integrar esta garantía en el ciclo de entrenamiento CLI.
- No se cambia el default legacy ni el formato de checkpoints existentes hasta completar pruebas de migración.
- La validación física RTX 4060 permanece en issue #2 y al final.

### GDN + QSA

No se han encontrado referencias GDN, Gated DeltaNet ni QSA en el código indexado ni en las issues/PR abiertas consultadas. No se puede afirmar que esta rama implemente esa arquitectura ni que GQA sea su sustituto. QSA no está definido en el repositorio y no se expandirá por conjetura. Antes de consolidar la atención definitiva hay que recuperar la especificación original o documentar una nueva decisión explícita, con coste/beneficio y pruebas.
