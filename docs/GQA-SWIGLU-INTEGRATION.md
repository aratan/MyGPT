# GQA/SwiGLU integration contract

Status: GPT-level CPU training, parameter inventory, AdamW updates, hybrid Muon+AdamW optimizer API, incremental GQA inference and GPT model checkpoint v3 for uniform GQA+SwiGLU or legacy MHA+GELU are present on PR #40. `gpt_train` now exposes `--architecture legacy|gqa-swiglu` and `--num-kv-heads` for new CPU runs; legacy remains the default and resume restores the architecture from the model checkpoint. CUDA explicitly rejects GQA+SwiGLU until its port is complete. Selecting Muon from the training CLI, transactional hybrid resume, architecture-aware traces and CUDA integration remain pending. The separate TransformerBlock file format remains legacy-only.

## Verified baseline

At the current PR head:

- `src/gqa.rs` contains an independent CPU GQA primitive. Its K/V projection width is `num_kv_heads * head_dim`; Q and output projections remain embedding-width.
- `src/swiglu.rs` contains an independent CPU SwiGLU primitive with trainable `gate`, `up`, and `down` matrices.
- `src/transformer.rs` has an explicit `new_gqa_swiglu` block constructor, CPU GQA+SwiGLU forward, and a separate `forward_cached_gqa` path. Legacy constructors remain MHA+GELU. Traced forward and block serialization deliberately reject GQA/SwiGLU until their formats are versioned.
- `src/backprop.rs` has block-level GQA+SwiGLU backward and recurrent-gradient accumulation.
- `src/gpt.rs` exposes `GPT::new_gqa_swiglu`, routes forward/backward through the block architecture, enumerates 11 tensors for GQA+SwiGLU blocks and 10 for legacy blocks, and uses compact GQA KV caches for incremental inference. GPT checkpoint v3 writes an explicit architecture marker and KV-head count, then serializes the matching tensor layout. Readers retain v1/v2 legacy compatibility; v3 supports uniform GQA+SwiGLU and legacy MHA+GELU, and rejects mixed block architectures. Round-trip regression tests cover both model families; compatibility regressions reconstruct and load the pre-v3 v1 and v2 legacy layouts. The standalone `TransformerBlock::save/load` format is still legacy-only.
- `src/adamw.rs` supports an active-parameter mask, so a hybrid optimizer can delegate disjoint parameter groups without applying two updates to the same tensor. AdamW checkpoint v3 also stores the canonical parameter name and shape per slot; v1/v2 remain readable, while v3 rejects identity/shape mismatches.
- `GPT::parameter_count()` now sums the active canonical inventory for each block architecture. This corrects GQA/SwiGLU accounting; the legacy compatibility fields allocated inside each advanced block are still present and remain a separate memory-efficiency refactor. The GQA+SwiGLU constructor currently calls the legacy constructor first, so unused MHA/GELU weights are allocated before advanced weights; the memory duplication is confirmed by code inspection and is not yet fixed.
- `src/muon.rs` provides CPU MuonAdamW with selective matrix routing, momentum/Nesterov, Newton–Schulz, and serialized optimizer state.

## Required integration shape

1. Keep the existing constructor and legacy model loading mapped to MHA + GELU.
2. Preserve the shared pre-norm, attention, residual, pre-norm, feed-forward, residual contract.
3. Keep GPT parameter names, references, gradient references and decay flags in sync with the dynamic per-block inventory.
4. Cached forward must use the matching cache type/configuration; a cache from another architecture/configuration must fail explicitly.
5. Version block/model serialization. **GPT model checkpoint v3 is implemented**: legacy v1/v2 data still loads as MHA + GELU; v3 stores a model architecture marker and KV-head count before tensor payloads, computes architecture-specific payload sizes, and restores GQA/SwiGLU tensors into their matching projections. It rejects mixed block architectures and invalid GQA head configurations. The standalone block serializer is still pending. Never reinterpret old fc1/fc2 weights as SwiGLU.
6. Optimizer state must fingerprint parameter names, order and shapes; incompatible inventories must be rejected, never silently remapped positionally.
7. Architecture-aware traces are implemented in `TransformerBlock::forward_traced`: GQA records query-head attention and SwiGLU records `SiLU(gate) * up` activation statistics; legacy MHA+GELU remains supported.
8. Integrate the architecture and optimizer into the CLI and transactional resume path before enabling CUDA. `gpt_train` now exposes CPU `--architecture legacy|gqa-swiglu`, `--num-kv-heads`, and `--optimizer-type adamw|muon-adamw`; optimizer payload magic restores the matching state from the bundle. Legacy defaults and standalone AdamW resume remain supported.

## Acceptance gates before CUDA

- Legacy fixture: v1 model/checkpoint round-trip preserves MHA + GELU and existing output tolerance.
- New fixture: GQA (multiple KV groups) + SwiGLU model round-trip preserves architecture, dimensions, every parameter tensor and forward output (v3 regression test added; CI pending).
- Forward/backward finite checks and finite-difference checks for architecture parameters.
- One AdamW or MuonAdamW step changes exactly the assigned trainable tensors, preserves shape, and round-trips optimizer state; incompatible state is rejected.
- Full-sequence and incremental cached outputs agree for GQA; MQA and legacy MHA remain covered.
- Looped Prelude/Core/Coda shares physical block parameters and accumulates gradients across repeated Core applications.
- End-to-end CPU training can save, stop, resume, and continue without losing optimizer or loader state. The CLI integration test compares uninterrupted two-step training against one step + process restart + resume; model bytes, complete optimizer bytes and DataLoader state bytes must match exactly.
- CPU tests, Clippy and release build pass in CI. The CPU TTC vs Prelude/Core/Coda benchmark now runs for PRs targeting this architecture branch. It measures forward latency/throughput only; optimizer memory, activation peak, KV cache and quality still need dedicated measurements.

## Muon + AdamW partition

- Muon receives only selected internal 2D Transformer matrices: attention output projection and MLP projections (`gate/up/down` for SwiGLU or `fc1/fc2` for legacy).
- AdamW receives embeddings, LayerNorm, Q/K/V, vocabulary output and remaining parameters.
- The partition is disjoint; AdamW's active mask prevents double updates.
- Muon retains one momentum buffer per selected matrix instead of AdamW's two moments. This reduces persistent optimizer state only for those matrices. It does not reduce weights, gradients or activations; Newton–Schulz uses temporary buffers. Do not claim a global RAM/VRAM reduction without peak-memory and runtime benchmarks.
- A hybrid checkpoint stores both AdamW moments and Muon momentum in the existing checksummed bundle optimizer section. Payload magic distinguishes `MINIADAM` and `MINIMUON`; the CLI detects the type on resume and refuses Muon recovery from the AdamW-only legacy mirror. The separate optimizer mirror is now a copy of the complete optimizer payload, not a substitute for the bundle.

## Attention decision: GQA/MQA vs historical GDN + QSA

On 2026-12-09 the user explicitly requested MQA or GQA attention and SwiGLU MLP for this implementation; this PR implements that explicit direction. The older project note about GDN + QSA is not sufficiently specified: GDN was identified as Gated DeltaNet, but QSA has no confirmed expansion/equations or state/cache contract. This PR does not silently combine GDN with GQA. If GDN+QSA is still desired, it requires a separate architecture decision and comparative design before implementation.

## CUDA and hardware

CUDA GQA/SwiGLU and Muon are not integrated. The CLI rejects GQA/SwiGLU on new runs and resumed checkpoints, and `CudaTransformerBlock::from_cpu_with_precision` rejects advanced blocks directly; no MHA/GELU fallback is permitted. Muon is rejected by the CUDA trainer. Port only after CPU, optimizer, checkpoint and resume gates pass, reusing existing runtime and kernels. Physical RTX 4060 validation remains last in issue #2.

## Current PR #40 status — 2026-12-09

- Baseline code snapshot `a0ba87d507fbf1845fb57e83390d5ae1e6ea6bfb`: CI run #351 **success**.
- Documentation follow-up `cb6f6a2a4a334da01375ab3fe8ab03c308705b3d`: CI run #352 **success** for format, Clippy, tests and Release; the optional benchmark step was skipped.
- AdamW v3 implementation and parameter-count corrections, followed by GPT model checkpoint v3 and GQA/SwiGLU + legacy round-trip tests, are newer than run #352; CI for these changes has not yet been confirmed.
- The workflow's “Benchmark CPU Looped Transformer” step was **skipped**. It is not counted as a benchmark result for this PR.
- GPT checkpoint v3, CPU CLI integration for GQA/SwiGLU and MuonAdamW, and architecture-aware block traces are implemented.
- Run #48318819415 (CI #383) passed: 100 library tests, 9 `gpt_train` unit tests, CLI train/resume test, Clippy and release build. The exact interrupted-vs-continuous comparison was added and passed in CI #385.
- Run #48319455808 (CI #386) passed all checks and executed the initial CPU benchmark for legacy TTC, Prelude/Core/Coda and GQA+SwiGLU.
- Run #48320420380 (CI #389) passed Clippy, tests, release build and the expanded benchmark. Same-run medians: legacy TTC 3.111 ms/forward (10,285 tokens/s), Prelude/Core/Coda legacy 3.115 ms (10,272 tokens/s), GQA+SwiGLU Prelude/Core/Coda 3.245 ms (9,860 tokens/s). This is synthetic forward throughput on a GitHub runner, not a local RTX or full training benchmark.
- Footprint for this GQA+SwiGLU fixture (batch=1, 4 physical layers, KV capacity 64): 185,472 active trainable parameters; model checkpoint 741,988 bytes; KV cache capacity 65,536 bytes; serialized AdamW state 1,486,576 bytes; serialized MuonAdamW state 1,028,202 bytes (~30.8% smaller optimizer payload). This compares serialized persistent optimizer state only; it does not measure allocator peak, gradients, activations, Newton–Schulz scratch or total process RAM.
- CI #391 added synthetic CPU training-step timings on the same GQA+SwiGLU fixture (cycles=5, 15 measured steps): AdamW median 46.888 ms/step (682.5 tokens/s), loss 5.54143→4.75661; MuonAdamW median 118.870 ms/step (269.2 tokens/s), loss 5.54143→4.61582. Muon was ~2.54× slower on this CPU runner while using ~30.8% less serialized optimizer state. The tiny synthetic loss movement is not a quality benchmark; keep Muon opt-in until real-corpus training benchmarks justify it.
- CI #398 repeated the expanded benchmark after eliminating duplicate legacy tensors: forward medians 1.654 ms (legacy TTC), 1.717 ms (P/C/C legacy), 1.777 ms (GQA+SwiGLU P/C/C); synthetic training medians 34.899 ms/step (AdamW) and 81.846 ms/step (MuonAdamW), ~2.35× slower for Muon on that runner. Loss changed 5.54143→4.75661 (AdamW) and 5.54143→4.61582 (Muon); these are tiny synthetic batches, not quality evidence.

## Implementation log

- Added block-level GQA/MQA + SwiGLU forward, compact GQA cache and architecture-aware backward.
- Removed unused MHA/GELU parameter allocations from GQA/SwiGLU blocks: legacy attention and FC compatibility slots are metadata-only/empty. The benchmark fixture avoids 512 KiB of duplicate legacy tensors across four layers. CUDA block conversion now explicitly rejects advanced blocks.
- Added GPT-level construction, dynamic parameter inventory, backward dispatch and incremental inference.
- Added AdamW parameter masking and the CPU MuonAdamW API with disjoint routing and a prepared/validated hybrid update.
- Added documentation for architecture integration, optimizer state and the unresolved attention decision.
- Added AdamW v3 parameter identity/shape fingerprints, preserving v1/v2 readers, plus a regression test for same-count/different-shape models.
- Corrected GPT parameter-count reporting to use the active canonical inventory, with a GQA/SwiGLU regression assertion.
- Added GPT checkpoint v3 with architecture marker, KV-head metadata, architecture-specific tensor payloads and v1/v2 legacy readers; added advanced and legacy round-trip regression tests. CI for this increment remains unconfirmed.
- Added `gpt_train` selection for CPU GQA/SwiGLU and MuonAdamW, configurable Muon learning rate/momentum/Newton–Schulz steps, typed optimizer restoration, and rollback protection against AdamW-only mirrors.
- Added architecture-aware trace capture for GQA query heads and SwiGLU product activations, preserving the legacy trace path.
- Added `tests/gpt_train_cli.rs`: one-step GQA+SwiGLU/MuonAdamW training, transactional save, process restart, resume and second optimizer step. CI confirms Muon step counter 1 → 2.
- Remaining functional gates: expand CPU benchmarking to GQA/SwiGLU training, optimizer-state/weight/KV memory and loss quality; recover the GDN/QSA specification; port CUDA. Do not serialize the standalone block using the legacy format.
