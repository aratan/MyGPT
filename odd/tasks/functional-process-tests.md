# Functional Process Tests

## Specs

S1. Run each of the 4 binaries (`synth_data`, `tokenizer_train`, `gpt_train`, `gpt_chat`) end-to-end with real inputs and verify they produce expected outputs without errors.

S2. Fix any failures or bugs discovered during functional testing of each process.

S3. Record output quality metrics (training loss/perplexity, generated text coherence, expected-match scores) and speed metrics (wall time, tokens/s) for each process run.

## Tasks

T1. [S1] Functional test `synth_data`: generate synthetic conversations, verify format and determinism with seed.
T2. [S1] Functional test `tokenizer_train`: train BPE from corpus splits, verify vocab output and encode/decode roundtrip.
T3. [S1] Functional test `gpt_train` (CPU): train from scratch, verify checkpoint saved, loss decreases.
T4. [S1] Functional test `gpt_train` (CUDA): train on GPU, verify no CPU fallback, compare with CPU results.
T5. [S1] Functional test `gpt_chat`: generate text with greedy and sampling strategies, verify output quality.
T6. [S2] Fix any failures found in T1-T5.
T7. [S3] Document quality and speed results in a new section or file.

## Log

L1. User request (verbatim): "tines qu hacr pruebas funcionals d cada proceso, corrgir fallos y anotar calidad de salida y velocidad"