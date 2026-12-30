# CUDA GQA+SwiGLU Port

## Specs

S1. Implement Grouped Query Attention (GQA) kernels in the CUDA backend to support `--architecture gqa-swiglu` on GPU devices.

S2. Implement SwiGLU activation function kernels in the CUDA backend.

S3. Remove the CPU-only restriction for GQA+SwiGLU architecture in `gpt_train` when `--device cuda` is used.

S4. Verify that GQA+SwiGLU training on CUDA produces correct results (loss decreases, checkpoints save/load correctly).

## Tasks

T1. [S1] Analyze existing CPU GQA implementation (src/gqa.rs) and identify required CUDA kernels.
T2. [S1] Implement CUDA kernel for grouped query attention forward pass.
T3. [S1] Implement CUDA kernel for grouped query attention backward pass (gradients).
T4. [S2] Implement CUDA kernel for SwiGLU activation (forward + backward).
T5. [S3] Integrate GQA+SwiGLU blocks into CUDA transformer forward/backward paths.
T6. [S3] Remove CPU-only restriction in gpt_train for gqa-swiglu architecture on CUDA.
T7. [S4] Test GQA+SwiGLU training on CUDA: verify loss decreases, checkpoints work, no crashes.
T8. [S4] Add integration tests for CUDA GQA+SwiGLU functionality.

## Log

L1. User request (verbatim): "solucionalo" — in context of fixing the CUDA+GQA+SwiGLU limitation discovered during functional testing.