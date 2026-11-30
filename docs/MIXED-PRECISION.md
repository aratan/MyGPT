# Mixed precision CUDA: BF16 inference and training

## Semantics

`--dtype fp32` remains the default. `--dtype bf16` is available only with
`gpt_train --device cuda` and `gpt_chat --device cuda`.

The BF16 path uses BF16 operands for cuBLAS GEMMs and FP32 accumulation/output:

- FP32 master weights remain authoritative.
- Q/K/V, attention output, MLP projections and vocabulary projection use BF16
  weight copies and BF16-quantized GEMM inputs.
- GEMM accumulation and outputs remain FP32.
- Activations retained for the backward tape, gradients, embedding tables,
  LayerNorm, GELU, attention softmax, residuals, cross-entropy, gradient clipping,
  AdamW moments and parameter updates remain FP32.
- AdamW updates the FP32 masters, then refreshes the existing BF16 weight copies
  in place. Checkpoints serialize only FP32 masters and FP32 optimizer state;
  BF16 copies are regenerated when the model is loaded.
- BF16 has the FP32 exponent width, so this path does not use FP16-style loss
  scaling. Non-finite loss/gradient checks remain active.

The full forward, recurrent TTC forward and cached decode use BF16 projections
when the model is constructed in BF16 mode. LayerNorm, attention and the rest of
the non-GEMM operations remain FP32.

## Usage

```bash
./target/release/gpt_train \
  --corpus data/train.txt \
  --tokenizer artifacts/tokenizer.bpe \
  --device cuda --dtype bf16 \
  --steps 200 --batch-size 4 --context-length 64
```

To resume in BF16, pass `--dtype bf16` again. The checkpoint stores FP32
parameters and optimizer state, not the execution precision; omitting the
option resumes in the default FP32 mode.

## Validation

GPU-conditional tests cover:

- BF16 linear projection against FP32, with FP32 accumulation.
- Full GPT forward/logit tolerance.
- BF16 backward loss and global gradient error against FP32.
- AdamW refresh of BF16 weight copies after updating FP32 masters.

These tests return early when no CUDA device is present. CI can validate
compilation and CPU-hosted test discovery, but cannot prove the GPU kernels run
correctly or measure performance. Physical validation on the target GPU remains
required before removing the draft status from the CUDA integration PR.

## Memory and performance limits

- BF16 copies add approximately 50% of the size of the projected FP32 weights;
  they do not reduce memory for master weights.
- Activations and backward tape remain FP32 in this first implementation, so
  this is a Tensor Core compute path, not an activation-memory optimization.
- No performance claim is made until FP32/BF16 training throughput, peak VRAM,
  loss stability and validation quality are measured on the target GPU.
- FP16 is not implemented.
