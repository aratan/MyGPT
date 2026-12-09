# GQA/SwiGLU integration contract

Status: design/implementation boundary for the follow-up to PR #40. This document does not claim that GPT training or inference uses GQA/SwiGLU yet.

## Verified baseline

At the current PR head:

- `src/gqa.rs` contains an independent CPU GQA primitive. Its K/V projection width is `num_kv_heads * head_dim`; Q and output projections remain embedding-width.
- `src/swiglu.rs` contains an independent CPU SwiGLU primitive with trainable `gate`, `up`, and `down` matrices.
- `src/transformer.rs` still owns `CausalSelfAttention`, `fc1_weights`, and `fc2_weights`; its forward, cached forward, traced forward, and block file format are MHA + GELU.
- `src/backprop.rs` still exposes fixed attention gradients and `fc1_weights/fc2_weights`; `GPTGradients::tensors{,_mut}` assumes ten parameter tensors per block.
- `src/gpt.rs` has `BLOCK_PARAMETERS = 10`; parameter enumeration, mutable access, specs, and validation rely on fixed slot indices. Loop-topology tests also refer to those indices.
- `src/adamw.rs` is already tensor-list driven through GPT's parameter accessors. It should not need a second optimizer; it needs a stable, architecture-aware parameter enumeration.
- Block serialization in `src/transformer.rs` is version 1 and stores fixed MHA/GELU tensors. GPT serialization is also versioned separately in `src/gpt.rs`.

## Required integration shape

1. Introduce an explicit feed-forward/attention architecture descriptor on each block (or a single block configuration), with validated dimensions. Keep the existing constructor and legacy model loading mapped to MHA + GELU.
2. Keep the forward contract shared: pre-norm, attention, residual, pre-norm, feed-forward, residual. Dispatch only the attention and feed-forward implementations; do not duplicate the block or residual/norm logic.
3. Represent block gradients in the same architecture-aware shape as block parameters. GQA contributes Q/K/V/O; SwiGLU contributes gate/up/down. Legacy MHA/GELU contributes its existing Q/K/V/O + fc1/fc2. Zeroing, accumulation, scaling, clipping, and finite checks must traverse the same ordered tensor inventory.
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
