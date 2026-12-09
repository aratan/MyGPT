# GQA/SwiGLU integration contract

Status: GPT-level CPU training, parameter inventory, AdamW updates, hybrid Muon+AdamW optimizer API and incremental GQA inference are present on PR #40. The command-line trainer still defaults to AdamW; selecting Muon from the training CLI, versioned GQA/SwiGLU model checkpoints, trace support and CUDA integration remain pending.

## Verified baseline

At the current PR head:

- `src/gqa.rs` contains an independent CPU GQA primitive. Its K/V projection width is `num_kv_heads * head_dim`; Q and output projections remain embedding-width.
- `src/swiglu.rs` contains an independent CPU SwiGLU primitive with trainable `gate`, `up`, and `down` matrices.
- `src/transformer.rs` has an explicit `new_gqa_swiglu` block constructor, CPU GQA+SwiGLU forward, and a separate `forward_cached_gqa` path. Legacy constructors remain MHA+GELU. Traced forward and block serialization deliberately reject GQA/SwiGLU until their formats are versioned.
- `src/backprop.rs` has block-level GQA+SwiGLU backward and recurrent-gradient accumulation.
- `src/gpt.rs` exposes `GPT::new_gqa_swiglu`, routes forward/backward through the block architecture, enumerates 11 tensors for GQA+SwiGLU blocks and 10 for legacy blocks, and uses compact GQA KV caches for incremental inference. The legacy checkpoint writer explicitly rejects GQA/SwiGLU.
- `src/adamw.rs` supports an active-parameter mask, so a hybrid optimizer can delegate disjoint parameter groups without applying two updates to the same tensor. AdamW checkpoint v3 also stores the canonical parameter name and shape per slot; v1/v2 remain readable, while v3 rejects identity/shape mismatches.
- `GPT::parameter_count()` now sums the active canonical inventory for each block architecture. This corrects GQA/SwiGLU accounting; the legacy compatibility fields allocated inside each advanced block are still present and remain a separate memory-efficiency refactor.
- `src/muon.rs` provides CPU MuonAdamW with selective matrix routing, momentum/Nesterov, Newton–Schulz, and serialized optimizer state.

## Required integration shape

1. Keep the existing constructor and legacy model loading mapped to MHA + GELU.
2. Preserve the shared pre-norm, attention, residual, pre-norm, feed-forward, residual contract.
3. Keep GPT parameter names, references, gradient references and decay flags in sync with the dynamic per-block inventory.
4. Cached forward must use the matching cache type/configuration; a cache from another architecture/configuration must fail explicitly.
5. Version block/model serialization. Legacy v1 data must load as its original MHA + GELU architecture. New formats must store architecture kind and dimensions before tensors, validate all tensor shapes and payload length, and never reinterpret old fc1/fc2 weights as SwiGLU.
6. Optimizer state must fingerprint parameter names, order and shapes; incompatible inventories must be rejected, never silently remapped positionally.
7. Implement architecture-aware traces while preserving legacy GELU trace semantics.
8. Integrate the architecture and optimizer into the CLI and transactional resume path before enabling CUDA.

## Acceptance gates before CUDA

- Legacy fixture: v1 model/checkpoint round-trip preserves MHA + GELU and existing output tolerance.
- New fixture: GQA (multiple KV groups) + SwiGLU model round-trip preserves architecture, dimensions, and every parameter tensor.
- Forward/backward finite checks and finite-difference checks for architecture parameters.
- One AdamW or MuonAdamW step changes exactly the assigned trainable tensors, preserves shape, and round-trips optimizer state; incompatible state is rejected.
- Full-sequence and incremental cached outputs agree for GQA; MQA and legacy MHA remain covered.
- Looped Prelude/Core/Coda shares physical block parameters and accumulates gradients across repeated Core applications.
- End-to-end CPU training can save, stop, resume, and continue without losing optimizer or loader state.
- CPU tests, Clippy, release build, and a reproducible CPU benchmark pass in CI.

## Muon + AdamW partition

- Muon receives only selected internal 2D Transformer matrices: attention output projection and MLP projections (`gate/up/down` for SwiGLU or `fc1/fc2` for legacy).
- AdamW receives embeddings, LayerNorm, Q/K/V, vocabulary output and remaining parameters.
- The partition is disjoint; AdamW's active mask prevents double updates.
- Muon retains one momentum buffer per selected matrix instead of AdamW's two moments. This reduces persistent optimizer state only for those matrices. It does not reduce weights, gradients or activations; Newton–Schulz uses temporary buffers. Do not claim a global RAM/VRAM reduction without peak-memory and runtime benchmarks.
- A hybrid checkpoint must store both AdamW moments and Muon momentum. Never resume it from an AdamW-only mirror.

## Attention decision: GDN + QSA

The user's earlier project context identifies GDN as **Gated DeltaNet**, a recurrent/linear attention family with gated forgetting and state updates. The exact equations, head/state configuration and implementation contract have not been recovered. **QSA remains undefined**: no confirmed expansion, variant or equations are available. GDN and GQA are not synonyms or equivalent variants. Do not replace the historical GDN+QSA direction with GQA or change defaults by assumption. Recover the original QSA specification or document an explicit new decision with equations, state/cache semantics, complexity, and comparative tests.

## CUDA and hardware

CUDA GQA/SwiGLU and Muon are not integrated. Do not enable the new architecture on CUDA or allow silent fallback. Port only after CPU, optimizer, checkpoint and resume gates pass, reusing existing runtime and kernels. Physical RTX 4060 validation remains last in issue #2.

## Current PR #40 status — 2026-12-09

- Baseline code snapshot `a0ba87d507fbf1845fb57e83390d5ae1e6ea6bfb`: CI run #351 **success**.
- Documentation follow-up `cb6f6a2a4a334da01375ab3fe8ab03c308705b3d`: CI run #352 **success** for format, Clippy, tests and Release; the optional benchmark step was skipped.
- AdamW v3 implementation commit `d465a3757c0685df709d92c3213cf8be1aafa0b3` and regression-test commit `12903478a0792d5ead9d168f89a9fed39dc85772` are newer than run #352; their CI status has not yet been confirmed.
- The workflow's “Benchmark CPU Looped Transformer” step was **skipped**. It is not counted as a benchmark result for this PR.
- CI validates the current Rust/CPU state, not the still-pending CLI, versioned model checkpoint, hybrid bundle, trace or CUDA integration.

## Implementation log

- Added block-level GQA/MQA + SwiGLU forward, compact GQA cache and architecture-aware backward.
- Added GPT-level construction, dynamic parameter inventory, backward dispatch and incremental inference.
- Added AdamW parameter masking and the CPU MuonAdamW API with disjoint routing and a prepared/validated hybrid update.
- Added documentation for architecture integration, optimizer state and the unresolved attention decision.
- Added AdamW v3 parameter identity/shape fingerprints, preserving v1/v2 readers, plus a regression test for same-count/different-shape models.
- Corrected GPT parameter-count reporting to use the active canonical inventory, with a GQA/SwiGLU regression assertion.
- Remaining implementation is coordinated across `gpt_train`, architecture-aware model serialization, hybrid bundle persistence and end-to-end resume. Do not patch only the CLI or serialize the new architecture using the legacy format.
