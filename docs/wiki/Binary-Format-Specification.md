# Binary Format Specification (v2)

ChronosDB v2 defines a **little-endian**, self-describing, checksum-verified binary wire format (`WIRE_VERSION_V2 = 2`; legacy `WIRE_VERSION_V1 = 1` is rejected). Every header and record ends with or embeds explicit `CRC32C` checksums, and tensor payloads carry `xxh3_64` value hashes.

---

## 1. Record Types & Magic Headers

| Magic | Constant | Purpose | Fixed Header / Record Size |
| :---: | :--- | :--- | :--- |
| `CKMF` | `MAGIC_MANIFEST` | `manifest.bin` series registry & segment list | `44 B` header (`MANIFEST_HEADER_LEN_V2`) + variable body |
| `CKSG` | `MAGIC_SEGMENT` | `sNNNNNN.seg` EOF segment footer | `64 B` (`SEG_FOOTER_LEN_V2`) |
| `CKCM` | `MAGIC_COMMIT` | `wal.log` step commit record | `40 B` header (`COMMIT_HEADER_LEN_V2`) + `24 B × n_entries` + `4 B` CRC |
| `CKBK` | `MAGIC_BLOCK` | Exact lossless tensor block | `80 B` header (`BLOCK_HEADER_LEN_V2`) + chunk directory & payload |
| `CKSM` | `MAGIC_SMALL` | Arbitrary metadata blob (`SmallRecord`) | `56 B` header (`SMALL_HEADER_LEN_V2`) + name + payload + `4 B` CRC |
| `CKVW` | `MAGIC_VIEW` | Controlled-lossy quantized weight view (`ViewUnit`) | `68 B` header (`VIEW_HEADER_LEN_V2`) + block entries + payload |
| `CKSU` | `MAGIC_SUMMARY` | Exact `f64` per-tensor per-step summary | `356 B` fixed record (`SUMMARY_RECORD_LEN_V2`) |

---

## 2. `CKBK` — Exact Tensor Block (`80 B` Header)

### Header Layout (`BlockHeader`)

| Offset | Size | Type | Field | Notes |
| :---: | :---: | :--- | :--- | :--- |
| `0` | `4` | `[u8; 4]` | `magic` | `"CKBK"` |
| `4` | `2` | `u16` | `version` | `2` |
| `6` | `2` | `u16` | `flags` | Bit `0`: `BLOCK_FLAG_HAS_DICT` (`1`) |
| `8` | `4` | `u32` | `header_len` | `>= 80` (forward-compatible) |
| `12` | `4` | `u32` | `tensor_id` | Manifest tensor ID |
| `16` | `8` | `u64` | `step_id` | Target step |
| `24` | `8` | `u64` | `ref_step_id` | Reference step (for `SubPrev`, `SubKeyframe`, or `DerivedExceptions`) |
| `32` | `4` | `u32` | `block_version` | Block format version (`1`) |
| `36` | `1` | `u8` | `tensor_class` | `0=Master`, `1=Derived`, `2=M`, `3=V`, `4=Buffer` |
| `37` | `1` | `u8` | `dtype` | `0..=12` (`F32`, `BF16`, `F16`, `F64`, `I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`, `Bool`) |
| `38` | `1` | `u8` | `pred_mode` | `0=None`, `1=SubPrev`, `2=SubKeyframe` |
| `39` | `1` | `u8` | `transform_mode` | `0=Identity`, `1=BytePlanes`, `2=Rotl1BytePlanes`, `3=DerivedExceptions` |
| `40` | `1` | `u8` | `derived_rule` | `0=None`, `1=RneBf16`, `2=RneFp16` |
| `41` | `1` | `u8` | `codec` | `0=None`, `1=Zstd` |
| `42` | `1` | `u8` | `chain_depth` | `0` for `None`; `1..=16` (`MAX_CHAIN_DEPTH`) for deltas |
| `43` | `1` | `u8` | `zstd_level` | Compression level |
| `44` | `4` | `u32` | `chunk_elems` | Nominal elements per chunk (`65_536` default) |
| `48` | `4` | `u32` | `n_chunks` | Number of chunks |
| `52` | `8` | `u64` | `n_elems` | Total elements in tensor |
| `60` | `8` | `u64` | `payload_len` | Payload byte length following header |
| `68` | `8` | `u64` | `value_hash` | `xxh3_64` over raw uncompressed little-endian tensor bytes |
| `76` | `4` | `u32` | `header_crc` | `CRC32C` over bytes `0..header_len-4` |

### Standard Payload Directory & Packed `PlaneDesc`
For non-derived blocks, the payload begins with `[ChunkDir][ChunkHashes][PlaneDescs]` followed by `plane_data`:
- **`ChunkDir`:** `n_chunks × u32` (`chunk_elem_count`)
- **`ChunkHashes`:** `n_chunks × u64` (`xxh3_64` of each chunk's raw bytes)
- **`PlaneDescs`:** `(n_chunks × k_planes) × u32`, where each 32-bit packed `PlaneDesc` stores:
  - Bits `31..29` (`3 bits`): `PlaneCodec` (`0=Raw`, `1=Zstd`, `2=ConstByte`, `3=RleZero`)
  - Bits `28..0` (`29 bits`): `compressed_len` (`<= 512 MiB - 1 B`)

---

## 3. `CKMF` — Manifest (`manifest.bin`, `44 B` Header)

| Offset | Size | Type | Field |
| :---: | :---: | :--- | :--- |
| `0` | `4` | `[u8; 4]` | `magic` (`"CKMF"`) |
| `4` | `2` | `u16` | `version` (`2`) |
| `6` | `2` | `u16` | `flags` (`0`) |
| `8` | `4` | `u32` | `header_len` (`44`) |
| `12` | `8` | `u64` | `series_epoch` |
| `20` | `4` | `u32` | `segment_steps` |
| `24` | `1` | `u8` | `max_chain_depth` |
| `25` | `1` | `u8` | `exact_zstd_level` |
| `26` | `1` | `u8` | `view_flags` (bit `0` = `MANIFEST_VIEW_FLAG_ENABLED`) |
| `27` | `1` | `u8` | `view_zstd_level` |
| `28` | `4` | `u32` | `n_tensors` |
| `32` | `4` | `u32` | `n_segments` |
| `36` | `4` | `u32` | `body_crc` (`CRC32C` over body) |
| `40` | `4` | `u32` | `header_crc` (`CRC32C` over bytes `0..40`) |

Body contents:
1. `ViewConfig` body (`32 B`: `block_elems`, `view_keyframe`, `tau_f32`, `tau_bf16`, `tau_f16`, `dtype_mask`, `11 B` reserved `0`)
2. `n_tensors` variable-length `TensorSchema` entries (`tensor_id`, `tensor_class`, `dtype`, `ndim`, `shape[ndim]`, `name_len`, `name_utf8`)
3. `n_segments` fixed `44 B` `SegmentMeta` entries (`segment_id`, `reserved=0`, `first_step`, `last_step`, `step_count`, `n_records`, `file_len`)

---

## 4. `CKSG` — Unified Segment (`sNNNNNN.seg`) & EOF Footer (`64 B`)

A segment file stores five sections in order (`[SEC_SUMMARY, SEC_VIEW, SEC_WEIGHTS, SEC_OPTIMIZER, SEC_SMALL]`), followed by a `zstd`-compressed `SegmentIndexTable` (`DEFAULT_SEG_INDEX_ZSTD_LEVEL = 3`) and a fixed `64 B` `SegmentFooter` at EOF:

| Offset | Size | Type | Field |
| :---: | :---: | :--- | :--- |
| `0` | `4` | `[u8; 4]` | `magic` (`"CKSG"`) |
| `4` | `2` | `u16` | `version` (`2`) |
| `6` | `2` | `u16` | `flags` (`0`) |
| `8` | `4` | `u32` | `segment_id` |
| `12` | `4` | `u32` | `reserved` (`0`) |
| `16` | `8` | `u64` | `index_offset` |
| `24` | `8` | `u64` | `index_comp_len` |
| `32` | `8` | `u64` | `index_raw_len` |
| `40` | `4` | `u32` | `index_crc` (`CRC32C` of compressed index) |
| `44` | `8` | `u64` | `first_step` |
| `52` | `8` | `u64` | `last_step` |
| `60` | `4` | `u32` | `footer_crc` (`CRC32C` of bytes `0..60`) |

Inside `SegmentIndexTable`:
- `5 × (u64 offset, u64 len)` section spans (`80 B`) + 4 counts (`n_summaries`, `n_views`, `n_blocks`, `n_smalls`, `16 B`)
- `SegSummaryEntry` (`28 B`), `SegViewEntry` (`36 B`), `SegBlockEntry` (`40 B`), and `SegSmallEntry` (`28 B + name_len`)

---

## 5. `CKCM` — WAL Step Commit (`wal.log`, `40 B` Header)

- **Header (`40 B`):** `magic="CKCM"`, `version=2`, `flags=0`, `header_len=40`, `step_id` (`u64`), `n_entries` (`u32`), `payload_len` (`u64`), `reserved=0`, `header_crc` (`u32`).
- **Payload (`n_entries × 24 B`):** Array of `WalRecordEntry` (`kind`: `0=ExactBlock`, `1=Small`, `2=View`, `3=Summary`; `tensor_class`; `reserved=0`; `tensor_id`; `file_offset`; `total_len`), followed by a `4 B` `payload_crc`.

---

## 6. `CKSM` (`56 B` Header), `CKVW` (`68 B` Header), and `CKSU` (`356 B` Fixed)

- **`CKSM` (`SmallRecord`):** `magic="CKSM"`, `version=2`, `flags=0`, `header_len=56`, `step_id` (`u64`), `name_len` (`u32`), `codec` (`u8`: `0=None`, `1=Zstd`), `3 B` reserved, `raw_len` (`u64`), `payload_len` (`u64`), `value_hash` (`u64`), `header_crc` (`u32`), followed by `name_utf8`, `stored_payload`, and `4 B` `payload_crc`.
- **`CKVW` (`ViewUnit`):** `magic="CKVW"`, `version=2`, `flags` (bit `0` = `VIEW_FLAG_IS_KEYFRAME`), `header_len=68`, `tensor_id` (`u32`), `step_id` (`u64`), `ref_step_id` (`u64`, `u64::MAX` for keyframes), `n_elems` (`u64`), `block_elems` (`u32`), `n_blocks` (`u32`), `q` (`f32`), `residual_codec` (`0=ZstdBytePlanes`), `zstd_level` (`u8`), `2 B` reserved, `payload_len` (`u64`), `header_crc` (`u32`). Followed by `n_blocks × 16 B` `ViewBlockEntry` (`mode`: `0=Intra`, `1=Delta`, `2=Raw`; `n_active_planes`; `2 B` reserved; `data_len`; `xxh3_64`) and block byte planes.
- **`CKSU` (`TensorSummary`, `356 B`):** `magic="CKSU"`, `version=2`, `flags` (`HAS_M=1`, `HAS_V=2`, `HAS_UPD_REF=4`, `HAS_NEG_V=8`), `step_id` (`u64`), `tensor_id` (`u32`), `v_zeros` (`u32`), `nonfinite` (`u64`), `upd_ref_step` (`u64`), 7 × `f64` metrics (`w_norm`, `m_norm`, `m_absmax`, `v_min`, `v_max`, `upd_norm`, `upd_ratio`), `v_hist` (`64 × u32`), `crc32c` (`u32`).

---

## 7. Untrusted Input & DoS Bounds

All decoders validate sizes strictly before allocating memory:

| Guard Constant | Limit | Protects |
| :--- | :--- | :--- |
| `STREAM_PREALLOC_CAP` | `64 KiB` | Initial `Vec::with_capacity` cap on streaming decompression |
| `MAX_BLOCK_RAW_BYTES` | `16 GiB` | Per-`CKBK` decoded tensor byte cap |
| `MAX_PLANE_COMPRESSED_LEN` | `512 MiB - 1 B` | 29-bit `PlaneDesc` span bound |
| `MAX_SMALL_RECORD_RAW_BYTES` | `256 MiB` | Uncompressed `CKSM` payload cap |
| `MAX_SMALL_NAME_BYTES` | `64 KiB` | `SmallRecord` UTF-8 key cap |
| `MAX_COMMIT_PAYLOAD_BYTES` | `64 MiB` | `CKCM` commit entry array cap |
| `MAX_SEG_INDEX_RAW_BYTES` / `COMP_BYTES` | `64 MiB` / `64 MiB` | Compressed/decompressed `SegmentIndexTable` cap |
| `MAX_VIEW_BLOCKS` / `MAX_VIEW_BLOCK_RAW_BYTES` | `1,048,576` / `256 MiB` | `CKVW` view block counts & sizes |
| `MAX_CHAIN_DEPTH` | `16` | Maximum temporal delta chain length |

---

**Next:** [Storage Engine and Durability](Storage-Engine-and-Durability) · [Python API Reference](Python-API-Reference)
