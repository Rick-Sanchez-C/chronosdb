# Compression and Encoding

ChronosDB achieves both **high lossless compression ratios** and **fast encoding throughput** by exploiting structural properties specific to ML training checkpoints rather than treating tensor buffers as opaque byte streams.

---

## 1. Semantic Tensor Classes (`TensorClass`)

Every tensor in ChronosDB is tagged with one of five semantic classes (via `TensorInput(..., tensor_class=...)` or automatic framework classifiers):

| `TensorClass` | Wire ID | Typical ML Role | Compression & Lifecycle Behavior |
| :--- | :---: | :--- | :--- |
| `master` | `0` | `fp32` master weights (or primary weights when no master copy exists) | Eligible for temporal deltas (`SUB_PREV` / `SUB_KEYFRAME`), `CKVW` views, `CKSU` `w_norm` & `upd_norm` |
| `derived` | `1` | Low-precision training weights (`bf16` / `f16`) cast from `master` | Encoded via **`DERIVED_RNE`** relative to the same step's `master` tensor (falls back to normal block if no matching `master` exists) |
| `m` | `2` | Optimizer 1st moment (`AdamW` `exp_avg`, momentum) | Temporal deltas bounded by `m_max_chain_depth` (default `0` = keyframes unless enabled); feeds `CKSU` `m_norm`/`m_absmax` |
| `v` | `3` | Optimizer 2nd moment (`AdamW` `exp_avg_sq`) | Temporal deltas (`max_chain_depth`); feeds `CKSU` `v_min`/`v_max`/`v_hist`/`v_zeros` |
| `buffer` | `4` | Non-trainable buffers, quantized optimizer states (`uint8`, `absmax`), RNG/misc tensors | Compressed with byte-plane transforms and temporal deltas when beneficial |

> [!NOTE]
> `normalize_tensor_class` accepts `"master"`, `"derived"`, `"m"`, `"v"`, and `"buffer"` (case-insensitive, whitespace-trimmed). Any other value raises `ValueError`.

---

## 2. Supported Element Data Types (`DType`)

ChronosDB supports **13** exact element types:

| Group | `DType` | Wire ID | Width (bytes) | Default Keyframe Transform (`PredMode::None`) |
| :--- | :--- | :---: | :---: | :--- |
| Floating Point | `f32`, `bf16`, `f16`, `f64` | `0..3` | `4, 2, 2, 8` | `Rotl1BytePlanes` |
| Signed Integer | `i8`, `i16`, `i32`, `i64` | `4, 6, 8, 10` | `1, 2, 4, 8` | `Identity` (1B) / `BytePlanes` (2B–8B) |
| Unsigned Integer | `u8`, `u16`, `u32`, `u64` | `5, 7, 9, 11` | `1, 2, 4, 8` | `Identity` (1B) / `BytePlanes` (2B–8B) |
| Boolean | `bool` | `12` | `1` | `Identity` |

---

## 3. `DERIVED_RNE` (`fp32 -> bf16` / `fp16` Deduplication)

In mixed-precision training, `bf16` or `f16` model weights (`derived`) are almost always the deterministic IEEE-754 Round-to-Nearest-Even (`RNE`) rounding of the `fp32` `master` weights already saved in the same checkpoint.

ChronosDB eliminates this redundancy without losing a single bit:
1. Using deterministic software IEEE-754 rounding (`rne_f32_to_bf16` / `rne_f32_to_fp16`), the encoder computes the predicted `bf16`/`f16` bit pattern from the step's `master` tensor.
2. Any element whose actual bits differ from the `RNE(master)` prediction (for instance, custom stochastic rounding or preserved NaN payloads) is recorded in a compressed **sparse exception list** (`TransformMode::DerivedExceptions`).
3. On decode, ChronosDB computes `RNE(master)` in parallel (`rayon`) and patches the sparse exceptions—reconstructing the `derived` tensor **bit-for-bit**.

---

## 4. Temporal Delta Encoding (`SUB_PREV` & `SUB_KEYFRAME`)

Consecutive training steps change slowly relative to the raw magnitude of weights and second moments. ChronosDB models temporal correlation in integer bit-space (or typed arithmetic subtraction with wrap-around) so reconstruction is 100% lossless:

- **`PredMode::None` (`chain_depth = 0`):** Standalone keyframe.
- **`PredMode::SubPrev` (`chain_depth = 1..=max_chain_depth`):** Encodes residual relative to the previous step's tensor (`exact_prev_cache` hit avoids disk reads during training).
- **`PredMode::SubKeyframe` (`chain_depth = 1..=max_chain_depth`):** Encodes residual directly against an anchor keyframe, keeping chains shallow (`chain_depth = 1`) across up to `max_keyframe_span` (default `8`) steps.

### Adaptive Savings Gate & `PredictorPolicy`
Delta encoding is never forced blindly when gradients or moments are noisy:
- **`min_delta_savings_pct` (default `10%`):** A delta block is chosen only if it reduces compressed size by at least `min_delta_savings_pct` relative to `PredMode::None`.
- **`PredictorPolicy::Sampled` (default):** Samples up to `2` chunks (`<= 1 MiB`) via `sample_prefers_delta` / `sample_prefers_disk_keyframe` before compressing the full tensor once—avoiding full dual-compression CPU overhead.
- **`fast_ingest=True`:** Skips `PredMode::None` dual-encoding checks on `Master` and `V` once a chain is active (`prev_chain_depth >= 1`).

---

## 5. Byte-Plane Transforms & Per-Plane Codecs

Every standard `CKBK` block splits tensors into fixed-size chunks (`DEFAULT_CHUNK_ELEMS = 65_536` elements) compressed in parallel across `rayon` threads:

1. **Byte-Plane Split (`planes.rs`):**
   - **`Rotl1BytePlanes`:** Rotates each float word left by 1 bit (`word.rotate_left(1)`) before separating MSB-to-LSB planes `P_{K-1} .. P_0`. Rotating left by 1 bit moves the sign bit next to the exponent LSB, aligning the 8-bit IEEE-754 exponent into a single highly compressible plane!
   - **`BytePlanes`:** Separates MSB-to-LSB byte planes without bit rotation (used for delta residuals and multi-byte integers).
   - **`Identity`:** Keeps raw bytes contiguous (used for 1-byte dtypes `i8`, `u8`, `bool`).
2. **Per-Plane Codec Selection (`PlaneCodec`):**
   - **`ConstByte(b)`:** If all elements in a plane share the identical byte `b` (e.g., all-zero residual MSBs), ChronosDB stores **0 payload bytes**—only the 1-byte constant in `PlaneDesc`!
   - **`Raw`:** Stored uncompressed if `zstd` does not shrink the plane.
   - **`Zstd`:** Compressed with thread-local pooled `zstd::bulk::Compressor` at `exact_zstd_level` (default `3`), avoiding per-chunk `ZSTD_CCtx` allocations.

---

## 6. Strict IEEE-754 Bit-Exactness Guarantees

ChronosDB operates on **raw IEEE-754 bit patterns** rather than approximate floating-point arithmetic:
- Signed zeros (`+0.0` vs `-0.0`) are preserved bit-for-bit.
- Subnormal (denormal) floats are never flushed to zero.
- Quiet and signaling `NaN`s preserve their exact bit-level payloads.
- Positive and negative infinities are preserved identically.

This behavior is continuously fuzz-tested in `crates/chronosdb-core/tests/t1_ieee754_fuzz.rs` and verified via `SHA-256` in benchmark `B8`.

---

**Next:** [Storage Engine and Durability](Storage-Engine-and-Durability) · [Async Checkpointing & Tuning](Async-Checkpointing-and-Performance-Tuning)
