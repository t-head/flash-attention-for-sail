# FlashAttention 2.7.4 for PPU CHANGELOG

## [2.7.4+v1.0.0] - 2026-12

- Fixed FlashAttention-2 and FlashAttention-3 builds with PyTorch 2.14 by letting PyTorch select the C++ standard for its headers.
- Updated `actlize` and switched both implementations to read-only asynchronous copies for input data.
- Added FlashAttention-2 graph replay tests for training, variable-length batches and paged KV caches with changing page mappings.
- Added FlashAttention-3 graph replay tests that shorten the active query or cache length while keeping buffer sizes fixed.
- Added BF16 causal forward and backward tests for head dimension 203.
