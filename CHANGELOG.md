# Changelog

## [v0.1.13] - 2026-11-28

## What's Changed
* Fix NVRTC kernel compilation and add example training data by @aratan in https://github.com/aratan/MyGPT/pull/18


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.12...v0.1.13



## [v0.1.12] - 2026-11-28

## What's Changed
* feat(cuda): add autoregressive GPT generation by @aratan in https://github.com/aratan/MyGPT/pull/17


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.11...v0.1.12



## [Unreleased]

### Added
- CUDA GPT autoregressive generation proposal in PR #17: reuses the existing sampling configuration, repetition penalty, deterministic seed and EOT/END stopping conditions.

### Notes
- CUDA inference currently includes full GPT forward and TransformerBlock execution; physical NVIDIA GPU validation is still pending.
- The initial autoregressive path transfers logits to host for sampling and recomputes the full context per generated token. KV cache and GPU-side sampling are not included yet.

## [v0.1.11] - 2026-11-28

## What's Changed
* feat(cuda): execute full TransformerBlock on GPU by @aratan in https://github.com/aratan/MyGPT/pull/16


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.10...v0.1.11



## [v0.1.10] - 2026-11-28

## What's Changed
* feat(cuda): compose multi-head attention on GPU by @aratan in https://github.com/aratan/MyGPT/pull/15


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.9...v0.1.10



## [v0.1.9] - 2026-11-28

## What's Changed
* feat(cuda): implement causal multi-head attention by @aratan in https://github.com/aratan/MyGPT/pull/14


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.8...v0.1.9



## [v0.1.8] - 2026-11-28

## What's Changed
* fix(release): create annotated tags through GitHub API by @aratan in https://github.com/aratan/MyGPT/pull/12
* fix(release): repair automatic tag workflow YAML by @aratan in https://github.com/aratan/MyGPT/pull/13


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.7...v0.1.8



## [v0.1.7] - 2026-11-28

## What's Changed
* feat(cuda): add GELU activation for GPT MLP by @aratan in https://github.com/aratan/MyGPT/pull/10


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.6...v0.1.7



## [v0.1.6] - 2026-11-28

## What's Changed
* feat(cuda): add linear bias and positional embeddings by @aratan in https://github.com/aratan/MyGPT/pull/9


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.5...v0.1.6



## [v0.1.5] - 2026-11-28

## What's Changed
* feat(cuda): añadir embeddings y proyecciones lineales GPU by @aratan in https://github.com/aratan/MyGPT/pull/8


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.4...v0.1.5



## [v0.1.4] - 2026-11-28

## What's Changed
* feat(cuda): añadir backend tensorial residente FP32 by @aratan in https://github.com/aratan/MyGPT/pull/7


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.3...v0.1.4



## [v0.1.3] - 2026-11-28

## What's Changed
* feat(cuda): integrar NVRTC y kernels FP32 en main by @aratan in https://github.com/aratan/MyGPT/pull/6


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.2...v0.1.3



## [v0.1.2] - 2026-11-28

**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.1...v0.1.2



## [v0.1.1] - 2026-11-28

## What's Changed
* Endurecer persistencia y validación de checkpoints by @aratan in https://github.com/aratan/MyGPT/pull/1


**Full Changelog**: https://github.com/aratan/MyGPT/compare/v0.1.0...v0.1.1



El historial de cambios por versión se genera automáticamente al publicar cada GitHub Release.
Consulta [Releases](https://github.com/aratan/MyGPT/releases) para las novedades, correcciones,
cambios incompatibles, artefactos y hashes SHA-256 de cada versión.

Las etiquetas de PR controlan el incremento SemVer:
- `release:major`: cambio incompatible.
- `release:minor`: funcionalidad compatible.
- `release:patch` o sin etiqueta: corrección o mejora compatible.
- `release:skip`: no publicar una versión para esa PR.
