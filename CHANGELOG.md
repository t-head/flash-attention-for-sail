# FlashAttention 2.7.2 for PPU CHANGELOG

## [2.7.2+v1.0.0] - 2026-12

- Fixed FlashAttention-2 builds with PyTorch 2.14 by letting PyTorch select the C++ standard for its headers.
- Updated `actlize` and adapted the PPU matrix multiplication and accumulator conversion code.
- Switched FlashAttention-2 to read-only asynchronous copies for input data.
- Added graph replay tests for training, variable-length batches and KV caches with changing lengths, cache slots and page mappings.
- Added BF16 causal forward and backward tests for head dimension 203 to cover dimensions that are not multiples of eight.
- Added a manual PyTorch integration workflow for native multi-head attention and distributed training tests.
