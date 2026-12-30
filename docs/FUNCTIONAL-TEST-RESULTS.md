# Functional Process Test Results

**Date**: 2026-06-30  
**Hardware**: RTX 4060 Laptop GPU (8 GB VRAM), Arch Linux  
**Branch**: feat/functional-process-tests  
**Commit**: b36a117 + working tree

## Summary

All 4 binaries tested end-to-end with real inputs. No critical failures found. One architectural limitation documented: CUDA backend does not support GQA+SwiGLU (default architecture), requiring `--architecture legacy` for GPU training.

## T1: synth_data

**Status**: ✅ PASS  
**Command**: `synth_data --output /tmp/synth_test.txt --count 50 --seed 42 --overwrite`  
**Output**: 100 lines (50 conversations × 2 lines) in correct `<|user|>...<|eot|>\n<|assistant|>...<|eot|>` format  
**Determinism**: ✅ Identical output with same seed; different output with different seed  
**Speed**: ~0.1s for 50 conversations  

## T2: tokenizer_train

**Status**: ✅ PASS  
**Command**: `tokenizer_train --corpus data/conversations.txt --vocab-size 512 --output /tmp/tokenizer_test.bpe --overwrite`  
**Output**: 512 vocab tokens, 252 merges learned  
**Metrics**: 
- Tokens entrenamiento: 2071
- Tokens validación: 264
- Bytes por token: 2.96
- Encode/decode: correcto (internal verification)  
**Speed**: ~2s  

## T3: gpt_train (CPU)

**Status**: ✅ PASS  
**Command**: `gpt_train --corpus data/conversations.txt --tokenizer /tmp/tokenizer_test.bpe --steps 10 --batch-size 2 --context-length 64 --embedding-dim 128 --num-heads 4 --device cpu`  
**Architecture**: GQA+SwiGLU (default)  
**Quality**:
- Initial validation loss: 6.244
- Final validation loss: 6.121
- Loss decreased: ✅ (6.248 → 6.138 over 5 steps)
- Perplexity: 517 → 463  
**Speed**: 
- Average: 88.41 tokens/s
- Step time: ~1.2s per step  
**Checkpoint**: Saved successfully (gpt_checkpoint.bin + .ckpt bundle + optimizer state)  

## T4: gpt_train (CUDA)

**Status**: ⚠️ PARTIAL PASS (architectural limitation)  
**Issue**: CUDA backend does not support GQA+SwiGLU architecture (default for new models). Error: "GQA+SwiGLU solo está disponible en CPU; CUDA queda bloqueado hasta completar su port"  
**Workaround**: Use `--architecture legacy` for GPU training  

**Command (with workaround)**: `gpt_train --corpus data/conversations.txt --tokenizer /tmp/tokenizer_test.bpe --steps 10 --batch-size 2 --context-length 64 --embedding-dim 128 --num-heads 4 --architecture legacy --device cuda`  
**Quality**:
- Initial validation loss: 6.243
- Final validation loss: 6.112
- Loss decreased: ✅ (6.252 → 6.154 over 5 steps)
- Perplexity: 519 → 470  
**Speed**: 
- Average: 1148 tokens/s (**13x faster than CPU**)
- Step time: ~0.026s per step  
**VRAM**: 
- Final free: 47.2/7848.9 MiB
- Active buffers: 22.3 MiB
- Pool: 11.8 MiB
- Peak active: 33.2 MiB  
**Checkpoint**: Saved successfully  

## T5: gpt_chat

**Status**: ✅ PASS (functionality), ⚠️ LOW QUALITY (expected from undertrained model)  
**Commands tested**:
1. Greedy: `gpt_chat --model gpt_checkpoint.bin --tokenizer /tmp/tokenizer_test.bpe --prompt "¿Cuál es la capital de Francia?" --max-tokens 20 --strategy greedy --device cpu`
   - Output: minimal ("asistente> <|eot|>")
2. Sampling: `gpt_chat --model gpt_checkpoint.bin --tokenizer /tmp/tokenizer_test.bpe --prompt "¿Cuál es la capital de Francia?" --max-tokens 30 --strategy sampling --temperature 0.8 --top-k 10 --device cpu`
   - Output: "e o ación <|eot|>" (gibberish, expected from 5-10 training steps)
3. Expected evaluation: `gpt_chat --model gpt_checkpoint.bin --tokenizer /tmp/tokenizer_test.bpe --prompt "La capital de Francia es" --expected "París" --device cpu`
   - Output: token probabilities and cross-entropy (6.17) for each position  
**Functionality**: ✅ Generation works, evaluation mode works, both strategies execute without errors  
**Quality**: Low due to minimal training (5-10 steps on 30-line corpus)  

## T6: Failures Found

**Critical failures**: None  
**Architectural limitation**: CUDA backend does not support GQA+SwiGLU (default architecture). This is a known porting gap, not a bug. Workaround: use `--architecture legacy` for GPU training.  
**Quality issues**: Generated text is gibberish due to minimal training (expected behavior, not a failure)  

## T7: Performance Comparison

| Process | Device | Speed (tokens/s) | Time (5 steps) | Notes |
|---------|--------|------------------|----------------|-------|
| gpt_train | CPU | 88.41 | 6.76s | GQA+SwiGLU architecture |
| gpt_train | CUDA | 1148.02 | 0.52s | Legacy architecture, 13x speedup |

**Speedup**: CUDA provides ~13x throughput improvement over CPU for this workload.  

## Conclusions

1. All 4 binaries function correctly end-to-end
2. No critical bugs found requiring fixes
3. CUDA training requires `--architecture legacy` due to GQA+SwiGLU porting gap
4. CUDA provides significant speedup (13x) for training workloads
5. Model quality is low due to minimal training (expected, not a failure)
6. All checkpoints save/load correctly with transactional bundles

## Recommendations

1. Document CUDA+GQA+SwiGLU limitation prominently in README or help text
2. Consider adding `--architecture legacy` as automatic fallback when `--device cuda` is requested
3. For production use, train with more steps (1000+) on larger corpora to improve quality
4. The transactional checkpoint system works correctly and should be used for all training runs
