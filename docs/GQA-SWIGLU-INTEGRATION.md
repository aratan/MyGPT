# GQA/SwiGLU integration contract

Status: partial block-level implementation on PR #40. GPT-level training/inference, dynamic parameter inventory, AdamW and checkpoint migration are still pending.

## Verified baseline

At the current PR head:

- `src/gqa.rs` contains an independent CPU GQA primitive. Its K/V projection width is `num_kv_heads * head_dim`; Q and output projections remain embedding-width.
- `src/swiglu.rs` contains an independent CPU SwiGLU primitive with trainable `gate`, `up`, and `down` matrices.
- `src/transformer.rs` now has an explicit `new_gqa_swiglu` block constructor, CPU GQA+SwiGLU forward, and a separate `forward_cached_gqa` path. Legacy constructors remain MHA+GELU. Traced forward and block serialization deliberately reject GQA/SwiGLU until their formats are versioned.
- `src/backprop.rs` now has block-level GQA+SwiGLU backward and a recurrent-gradient accumulation helper. The legacy `TransformerBlockGradients` and `GPTGradients::tensors{,_mut}` still assume ten legacy parameter tensors per block.
- `src/gpt.rs` explicitly rejects GQA/SwiGLU blocks at model validation while the fixed gradient/optimizer/checkpoint inventories remain. This prevents silent use of legacy gradients, KV caches, or serialization with the new architecture.
- `src/gpt.rs` has `BLOCK_PARAMETERS = 10`; parameter enumeration, mutable access, specs, and validation rely on fixed slot indices. Loop-topology tests also refer to those indices.
- `src/adamw.rs` is already tensor-list driven through GPT's parameter accessors. It should not need a second optimizer; it needs a stable, architecture-aware parameter enumeration.
- Block serialization in `src/transformer.rs` is version 1 and stores fixed MHA/GELU tensors. GPT serialization is also versioned separately in `src/gpt.rs`.

## Required integration shape

1. Replace the current optional block-level GQA/SwiGLU paths with a canonical architecture descriptor and eliminate unused legacy tensors from new blocks. Keep the existing constructor and legacy model loading mapped to MHA + GELU.
2. Keep the shared forward contract: pre-norm, attention, residual, pre-norm, feed-forward, residual. The block-level CPU path now dispatches attention and feed-forward while sharing residual/norm logic.
3. Finish architecture-aware gradient storage in GPT. Block-level backward and accumulation now exist, but zeroing, scaling, clipping, finite checks, and GPT-wide accumulation still use the legacy inventory.
4. Replace the fixed ten-slot GPT parameter indexing with one canonical per-block tensor inventory. Parameter name, tensor reference, gradient reference, and weight-decay policy must come from the same ordering. Preserve the existing public accessors where practical, but do not keep a second hard-coded index table.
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
