# FlashAttention 2.8.2 for PPU CHANGELOG

## [2.8.2+v1.1.0] - 2026-12

- Added FlashAttention-3 backward support for BF16 and FP16 query-sparse attention (QSA) with paged KV caches and head dimension 256 on SM89. Grouped BF16 backward now supports KV pools of up to 64K tokens for GQA ratios up to 16.
- Accelerated BF16 and FP8 QSA prefill and decode on SM89 by reusing KV data across queries and improving split selection and reduction.
- Enabled optimized BF16 HD256 forward and decoupled prefill by default for supported inputs. Added KV tile sharing for long causal BF16 prefill with Q/K dimension 192 and V dimension 128 on SM89.
- Reduced SplitKV overhead for short single-token decode and improved FP8 HD256 paged KV loads. Added scheduling plan reuse for BF16 HD256 paged decode.
- Tuned HD64 and HD128 attention on SM80 and SM89 and reduced synchronization in deterministic BF16 HD256 backward.
- Added two opt-in SM89 forward optimizations, speculative softmax for HD128 and fused softmax for non-QSA FP8 E4M3. Both are disabled by default.
- Fixed incorrect results for unpaired HD128 query tiles on SM89 and restored FlashAttention-2 BF16 HD128 forward performance on ZW-810E.
- Fixed PyTorch 2.14 builds, added FlashAttention-3 compatibility with PPU SDK 2.2 and 2.3, and switched both implementations to read-only asynchronous copies for input data.
