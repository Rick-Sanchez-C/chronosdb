"""Comprehensive API, edge-case, bit-rot, and expected-exception coverage tests."""

from __future__ import annotations

import dataclasses
import json
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open

import chronosdb
from chronosdb import (
    ChronosCorruptionError,
    ChronosFormatError,
    ChronosIoError,
    ChronosStateError,
    PySeriesStore,
    SeriesStore,
    StepData,
    StoreMetrics,
    TensorInput,
    TensorOutput,
    VerifyReport,
    ViewConfig,
    adapters,
    io_safetensors,
    verify,
    zipnn_compress_tensor,
    zipnn_decompress_tensor,
    zstd_compress,
    zstd_decompress,
)
from chronosdb.types import normalize_tensor_class


def _parse_seg_entries(seg_bytes: bytes) -> dict[str, list[tuple[int, int]]]:
    idx_off, idx_comp_len = struct.unpack_from("<QQ", seg_bytes[-64:], 16)
    idx_raw = zstd_decompress(seg_bytes[idx_off : idx_off + idx_comp_len])
    n_sum, n_view, n_blk, n_sml = struct.unpack_from("<IIII", idx_raw, 80)
    pos = 96
    summaries: list[tuple[int, int]] = []
    for _ in range(n_sum):
        _sid, _tid, off, ln = struct.unpack_from("<QIQQ", idx_raw, pos)
        summaries.append((off, ln))
        pos += 28
    views: list[tuple[int, int]] = []
    for _ in range(n_view):
        _sid, _tid, _ref, off, ln = struct.unpack_from("<QIQQQ", idx_raw, pos)
        views.append((off, ln))
        pos += 36
    blocks: list[tuple[int, int]] = []
    for _ in range(n_blk):
        _sid, _tid, _tc, _pm, _cd, _res, _ref, off, ln = struct.unpack_from("<QIBBBBQQQ", idx_raw, pos)
        blocks.append((off, ln))
        pos += 40
    smalls: list[tuple[int, int]] = []
    for _ in range(n_sml):
        _sid, name_len = struct.unpack_from("<QI", idx_raw, pos)
        pos += 12 + name_len
        off, ln = struct.unpack_from("<QQ", idx_raw, pos)
        smalls.append((off, ln))
        pos += 16
    return {
        "summaries": summaries,
        "views": views,
        "blocks": blocks,
        "smalls": smalls,
    }


def test_store_lifecycle_create_open_overrides_flush_and_properties(tmp_path: Path) -> None:
    series_dir = tmp_path / "lifecycle_props"
    raw_schema = [("w", "master", "f32", (128,)), ("m", "m", "f32", (128,))]
    store = SeriesStore.create(
        series_dir,
        schema=raw_schema,
        segment_steps=8,
        max_chain_depth=4,
        fast_ingest=True,
        m_max_chain_depth=2,
        max_keyframe_span=4,
        min_delta_savings_pct=5,
        segment_max_bytes=16 * 1024,
        direct_segment_threshold_bytes=128 * 1024 * 1024,
    )
    assert store.path == series_dir
    assert store.flush() is None  # empty WAL returns None

    # Creating again over existing series directory must fail
    with pytest.raises(ChronosStateError, match="already exists"):
        SeriesStore.create(series_dir)

    rng = np.random.default_rng(11)
    base_w = rng.normal(0.0, 0.5, size=128).astype("<f4")
    base_m = rng.normal(0.0, 0.1, size=128).astype("<f4")
    for step in range(4):
        w = (base_w + step * 1e-3).astype("<f4")
        m = (base_m + step * 1e-4).astype("<f4")
        written = store.ingest_step(
            step,
            [TensorInput("w", w), TensorInput("m", m, tensor_class="m")],
            small_records=[("tag", f"s{step}".encode())],
        )
        assert written > 0

    flush_meta = store.flush()
    assert flush_meta is not None
    assert flush_meta["segment_id"] == 0
    assert flush_meta["first_step"] == 0
    assert flush_meta["last_step"] == 3
    assert flush_meta["step_count"] == 4
    assert flush_meta["n_records"] > 0
    assert flush_meta["file_len"] > 0
    assert store.flush() is None
    del store

    # Reopen passing ALL 8 runtime override kwargs (`configure_runtime_v2`)
    reopened = SeriesStore.open(
        series_dir,
        fast_ingest=False,
        max_view_cache_bytes=1024 * 1024,
        max_exact_prev_cache_bytes=2 * 1024 * 1024,
        segment_max_bytes=32 * 1024,
        direct_segment_threshold_bytes=64 * 1024 * 1024,
        min_delta_savings_pct=15,
        m_max_chain_depth=1,
        max_keyframe_span=2,
    )
    assert reopened.step_ids == [0, 1, 2, 3]
    bd = reopened.storage_breakdown()
    for key in (
        "summary_bytes",
        "view_bytes",
        "weights_bytes",
        "optimizer_bytes",
        "small_bytes",
        "wal_bytes",
        "index_and_footer_bytes",
        "manifest_bytes",
        "total_bytes",
    ):
        assert key in bd and bd[key] >= 0
    assert bd["total_bytes"] > 0

    rep = reopened.verify()
    assert isinstance(rep, VerifyReport)
    assert rep.verified_records == (
        rep.verified_summaries + rep.verified_views + rep.verified_blocks + rep.verified_smalls
    )


def test_segment_max_bytes_rotation_and_direct_segment_threshold(tmp_path: Path) -> None:
    # 1. segment_max_bytes forces rotation before segment_steps is reached
    rot_dir = tmp_path / "rotate_bytes"
    s_rot = SeriesStore.create(
        rot_dir,
        segment_steps=100,
        segment_max_bytes=2_048,
        view=ViewConfig(enabled=False),
    )
    rng = np.random.default_rng(3)
    for step in range(4):
        s_rot.ingest_step(step, [TensorInput("w", rng.standard_normal(4096, dtype=np.float32))])
    s_rot.flush()
    assert len(s_rot.segment_ids) >= 2
    assert s_rot.verify().n_steps == 4

    # 2. direct_segment_threshold_bytes bypasses WAL directly into segment
    dir_seg = tmp_path / "direct_seg"
    s_dir = SeriesStore.create(
        dir_seg,
        segment_steps=16,
        direct_segment_threshold_bytes=1_024,
        view=ViewConfig(enabled=False),
    )
    arr = rng.standard_normal(2048, dtype=np.float32)
    s_dir.ingest_step(0, [TensorInput("w", arr)])
    assert s_dir.segment_ids == [0]
    assert s_dir.wal_step_ids == []
    assert s_dir.read_step(0).get("w").raw_bytes() == arr.tobytes()
    assert s_dir.verify().n_steps == 1


def test_open_recover_prev_manifest_wal_dedup_temp_files_and_overrides(tmp_path: Path) -> None:
    series_dir = tmp_path / "recover_modes"
    store = SeriesStore.create(series_dir, segment_steps=16)
    arr0 = np.arange(128, dtype="<f4")
    arr1 = np.arange(128, dtype="<f4") + 1.0
    arr2 = np.arange(128, dtype="<f4") + 2.0
    store.ingest_step(0, [TensorInput("w", arr0)])
    store.flush()
    store.ingest_step(1, [TensorInput("w", arr1)])
    # Snapshot WAL containing step 1 BEFORE flushing so we can test WAL deduplication
    wal_backup = (series_dir / "wal.log").read_bytes()
    store.flush()
    # Flush step 2 so manifest.bin.prev already includes steps 0 & 1
    store.ingest_step(2, [TensorInput("w", arr2)])
    store.flush()
    del store

    # Corrupt primary manifest.bin, add orphan .tmp file, and restore WAL duplicating step 1
    (series_dir / "manifest.bin").write_bytes(b"NOPE" + b"\x00" * 64)
    (series_dir / "wal.log").write_bytes(wal_backup)
    (series_dir / "orphan_write.tmp").write_bytes(b"junk")

    rec, report = SeriesStore.open_recover(
        series_dir,
        fast_ingest=True,
        max_view_cache_bytes=512 * 1024,
        max_exact_prev_cache_bytes=512 * 1024,
        segment_max_bytes=1024 * 1024,
        direct_segment_threshold_bytes=16 * 1024 * 1024,
        min_delta_savings_pct=10,
        m_max_chain_depth=0,
        max_keyframe_span=8,
    )
    assert report.used_prev_manifest is True
    assert report.deduplicated_wal_steps >= 1
    assert report.cleaned_temp_files >= 1
    assert rec.step_ids == [0, 1]
    assert rec.read_step(0).get("w").raw_bytes() == arr0.tobytes()
    assert rec.read_step(1).get("w").raw_bytes() == arr1.tobytes()
    assert rec.verify().n_steps == 2


def test_open_store_payload_bit_rot_detection(tmp_path: Path) -> None:
    base_dir = tmp_path / "bitrot_base"
    store = SeriesStore.create(
        base_dir,
        segment_steps=2,
        view=ViewConfig(block_elems=64, dtypes=("f32",)),
    )
    for step in range(2):
        store.ingest_step(
            step,
            [TensorInput("w", np.arange(128, dtype="<f4") + step)],
            small_records={"note": b"hello"},
        )
    store.flush()
    # Add 1 WAL step so WAL payload corruption is also covered
    store.ingest_step(2, [TensorInput("w", np.arange(128, dtype="<f4") + 2.0)])
    del store

    seg_path = base_dir / "s000000.seg"
    orig_seg = seg_path.read_bytes()
    entries = _parse_seg_entries(orig_seg)

    # 1. Corrupt Summary record (CKSU) -> verify() & read_summary() fail with ChronosCorruptionError
    d_sum = tmp_path / "rot_sum"
    shutil.copytree(base_dir, d_sum)
    buf = bytearray(orig_seg)
    buf[entries["summaries"][0][0] + 24] ^= 0x01
    (d_sum / "s000000.seg").write_bytes(buf)
    s_sum = SeriesStore.open(d_sum)
    with pytest.raises(ChronosCorruptionError, match="CRC32C"):
        s_sum.read_summary([0])
    with pytest.raises(ChronosCorruptionError, match="CRC32C"):
        s_sum.verify()

    # 2. Corrupt View payload (CKVW) -> verify() & read_view() fail with ChronosCorruptionError
    d_view = tmp_path / "rot_view"
    shutil.copytree(base_dir, d_view)
    buf = bytearray(orig_seg)
    v_off, v_len = entries["views"][0]
    buf[v_off + v_len - 8] ^= 0x01
    (d_view / "s000000.seg").write_bytes(buf)
    s_view = SeriesStore.open(d_view)
    with pytest.raises(ChronosCorruptionError, match="CRC32C"):
        s_view.read_view([0])
    with pytest.raises(ChronosCorruptionError, match="CRC32C"):
        s_view.verify()

    # 3. Corrupt exact block payload (CKBK) -> verify() & read_step() fail with ChronosCorruptionError
    d_blk = tmp_path / "rot_blk"
    shutil.copytree(base_dir, d_blk)
    buf = bytearray(orig_seg)
    b_off, b_len = entries["blocks"][0]
    buf[b_off + b_len - 8] ^= 0x01
    (d_blk / "s000000.seg").write_bytes(buf)
    s_blk = SeriesStore.open(d_blk)
    with pytest.raises(ChronosCorruptionError, match="CRC32C"):
        s_blk.read_step(0)
    with pytest.raises(ChronosCorruptionError, match="CRC32C"):
        s_blk.verify()

    # 4. Corrupt SmallRecord payload (CKSM) -> verify() & read_step() fail with ChronosCorruptionError
    d_sml = tmp_path / "rot_sml"
    shutil.copytree(base_dir, d_sml)
    buf = bytearray(orig_seg)
    sm_off, sm_len = entries["smalls"][0]
    buf[sm_off + sm_len - 1] ^= 0x01
    (d_sml / "s000000.seg").write_bytes(buf)
    s_sml = SeriesStore.open(d_sml)
    with pytest.raises(ChronosCorruptionError, match="CRC32C"):
        s_sml.read_step(0)
    with pytest.raises(ChronosCorruptionError, match="CRC32C"):
        s_sml.verify()

    # 5. Corrupt WAL block payload (CKBK inside wal.log) -> verify() / read_step(2) fail
    d_wal = tmp_path / "rot_wal"
    shutil.copytree(base_dir, d_wal)
    wal_buf = bytearray((d_wal / "wal.log").read_bytes())
    ckbk_pos = wal_buf.find(b"CKBK")
    assert ckbk_pos >= 0
    wal_buf[ckbk_pos + 84] ^= 0x01
    (d_wal / "wal.log").write_bytes(wal_buf)
    with pytest.raises(ChronosCorruptionError, match="CRC32C"):
        SeriesStore.open(d_wal).verify()


def test_read_queries_filters_views_summaries_and_trajectory(tmp_path: Path) -> None:
    series_dir = tmp_path / "queries"
    vcfg = ViewConfig(block_elems=64, view_keyframe=4, dtypes=("f16",), tau=2e-3)
    assert vcfg.tau_f32 == 2e-3 and vcfg.tau_bf16 == 2e-3 and vcfg.tau_f16 == 2e-3

    with pytest.raises(ValueError, match="unsupported ViewConfig dtype"):
        ViewConfig(dtypes=("i32",))

    store = SeriesStore.create(series_dir, segment_steps=2, view=vcfg)
    w_f16_0 = np.linspace(-1.0, 1.0, 128, dtype="<f2")
    d_f16_0 = (w_f16_0 + 0.1).astype("<f2")
    w_f16_1 = np.linspace(-0.5, 1.5, 128, dtype="<f2")
    w_f32_nan = np.array([1.0, float("nan"), float("inf"), -2.0], dtype="<f4")
    neg_v = np.array([-0.5, 0.0, 1.0, 2.0], dtype="<f4")

    with pytest.warns(chronosdb.ChronosConfigWarning, match="view_enabled_for_low_precision"):
        store.ingest_step(
            0,
            {
                ("w", "master"): TensorInput("w", w_f16_0, tensor_class="master"),
                ("w", "derived"): TensorInput("w", d_f16_0, tensor_class="derived"),
                ("other", "master"): TensorInput("other", w_f32_nan, tensor_class="master"),
                ("other", "v"): TensorInput("other", neg_v, tensor_class="v"),
            },
        )
    store.ingest_step(
        1,
        [
            TensorInput("w", w_f16_1, tensor_class="master"),
            TensorInput("other", w_f32_nan + 1.0, tensor_class="master"),
        ],
    )
    # Step 2 stays in WAL (mixed WAL + segment trajectory)
    w_f16_2 = np.linspace(0.0, 2.0, 128, dtype="<f2")
    store.ingest_step(2, [TensorInput("w", w_f16_2, tensor_class="master")])

    # read_weights_items & read_weights with/without tensor_class filter
    items_map = store.read_weights_items([0])
    assert len(items_map[0]) == 3  # master w, derived w, master other
    w_filtered = store.read_weights([0], tensor_class="derived")
    assert set(w_filtered[0].keys()) == {"w"}
    assert w_filtered[0]["w"].raw_bytes() == d_f16_0.tobytes()

    w_mixed = store.read_weights([0])
    assert "master:w" in w_mixed[0] and "derived:w" in w_mixed[0] and "other" in w_mixed[0]

    with pytest.raises(ChronosStateError, match="not found"):
        store.read_weights([99])
    with pytest.raises(ValueError, match="unknown tensor_class"):
        store.read_weights([0], tensor_class="bogus")

    # View filtering, delta view rows in inspect_views, f16 view tolerance
    views_w = store.read_view([0, 1], tensors=["w"])
    assert set(views_w.keys()) == {0, 1}
    assert set(views_w[0].keys()) == {"w"}
    assert views_w[1]["w"].dtype == np.float32
    assert np.max(np.abs(views_w[1]["w"] - w_f16_1.astype(np.float32))) <= 4e-3
    v_rows = [r for r in store.inspect_views() if r["step_id"] == 1]
    assert v_rows and v_rows[0]["is_keyframe"] is False and v_rows[0]["ref_step_id"] == 0

    # Summary filtering + nonfinite + has_neg_v
    sums_other = store.read_summary([0], tensors=["other"])
    assert set(sums_other[0].keys()) == {"other"}
    assert sums_other[0]["other"].nonfinite == 2
    assert sums_other[0]["other"].has_neg_v is True

    # Trajectory across segment + WAL with step_ids=None
    traj = store.read_tensor_trajectory("w")
    assert sorted(traj.keys()) == [0, 1, 2]
    assert traj[2].raw_bytes() == w_f16_2.tobytes()
    assert store.read_tensor_trajectory("missing_tensor") == {}
    with pytest.raises(ChronosStateError, match="not found"):
        store.read_tensor_trajectory("w", step_ids=[999])
    with pytest.raises(ValueError, match="unknown tensor_class"):
        store.read_tensor_trajectory("w", tensor_class="invalid")

    # ViewConfig(enabled=False) produces empty views
    no_view_dir = tmp_path / "no_view"
    s_nv = SeriesStore.create(no_view_dir, view=ViewConfig(enabled=False))
    s_nv.ingest_step(0, [TensorInput("w", np.ones(16, dtype="<f4"))])
    assert s_nv.read_view([0])[0] == {}


def test_ingestion_coercion_pyseriesstore_validation_and_codecs(tmp_path: Path) -> None:
    store = SeriesStore.create(tmp_path / "coercion", segment_steps=8)
    store.wait_async()  # no-op when idle

    a = np.arange(8, dtype="<f4")
    b = np.arange(8, dtype="<f4") * 2.0
    # Mapping[str, ndarray] & sequence small_records
    store.ingest_step(0, {"a": a, "b": b}, small_records=[("k", memoryview(b"v0"))])
    # Mapping[(name, tc), ndarray] + async with small_records
    store.ingest_step_async(
        1,
        {("a", "master"): a + 1, ("a", "m"): b},
        small_records={"k": b"v1"},
    )
    store.wait_async()
    # 5-tuple sequence form via _coerce_tensors
    store.ingest_step(2, [("a", "master", "f32", (8,), a + 2)])
    assert store.step_ids == [0, 1, 2]
    assert store.read_step(1).small_records == {"k": b"v1"}

    # Empty tensor list is valid for small-record-only checkpoints
    store.ingest_step(3, [], small_records={"only_small": b"1"})
    s3 = store.read_step(3)
    assert s3.tensors == []
    assert s3.small_records == {"only_small": b"1"}

    # Invalid ingestion inputs & step invariants
    with pytest.raises(ChronosStateError, match="already exists"):
        store.ingest_step(1, {"a": a})
    with pytest.raises(OverflowError):
        store.ingest_step(-1, {"a": a})
    with pytest.raises(ChronosStateError, match="duplicate"):
        store.ingest_step(4, [TensorInput("a", a), TensorInput("a", a)])
    with pytest.raises(ValueError, match="small_record name"):
        store.ingest_step(4, {"a": a}, small_records={"": b"x"})
    with pytest.raises(TypeError, match="got item of type"):
        store.ingest_step(4, [12345])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="mapping tuple key"):
        store.ingest_step(4, {("only_one",): a})  # type: ignore[dict-item]

    # Direct PySeriesStore validation & parse_cache_budget edge cases
    with pytest.raises(TypeError, match="not bool"):
        PySeriesStore.create(str(tmp_path / "bad_bool"), max_exact_prev_cache_bytes=True)
    with pytest.raises(ValueError, match=">= 0"):
        PySeriesStore.create(str(tmp_path / "bad_neg"), max_exact_prev_cache_bytes=-1)
    with pytest.raises(ValueError, match="expected 'auto'"):
        PySeriesStore.create(str(tmp_path / "bad_str"), max_exact_prev_cache_bytes="nope")
    with pytest.raises(TypeError, match="non-negative int"):
        PySeriesStore.create(str(tmp_path / "bad_float"), max_exact_prev_cache_bytes=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="overflows usize"):
        PySeriesStore.create(str(tmp_path / "bad_huge"), max_exact_prev_cache_bytes=1 << 100)

    raw_store = PySeriesStore.create(str(tmp_path / "raw_py"))
    non_contig_mv = memoryview(np.arange(12, dtype="<f4").reshape(3, 4).T)
    with pytest.raises(ValueError, match="C-contiguous"):
        raw_store.ingest_step(0, [("w", "master", "f32", [4, 3], non_contig_mv)])
    be_mv = memoryview(np.array([1.0, 2.0], dtype=">f4"))
    with pytest.raises(ValueError, match="big-endian"):
        raw_store.ingest_step(0, [("w", "master", "f32", [2], be_mv)])
    with pytest.raises(TypeError, match="expected bytes"):
        raw_store.ingest_step(0, [("w", "master", "f32", [2], 42)])

    # Native zstd / zipnn corner cases
    empty_z = zstd_compress(b"")
    assert zstd_decompress(empty_z) == b""
    assert zstd_decompress(zstd_compress(b"abcd"), max_raw_bytes=4) == b"abcd"

    with pytest.raises(ValueError, match="unsupported dtype"):
        zipnn_compress_tensor(b"\x00" * 4, "complex64")
    with pytest.raises(ValueError, match="not divisible"):
        zipnn_compress_tensor(b"\x00\x01\x02", "f32")
    f64_raw = np.array([1.25, -3.5], dtype="<f8").tobytes()
    assert zipnn_decompress_tensor(zipnn_compress_tensor(f64_raw, "f64"), "f64") == f64_raw
    assert zipnn_decompress_tensor(zipnn_compress_tensor(b"", "f32"), "f32") == b""
    with pytest.raises(ValueError, match="unsupported dtype"):
        zipnn_decompress_tensor(b"\x00", "complex64")
    bad_plane_zstd = bytes([2]) + struct.pack("<II", 4, 4) + b"bad!"
    with pytest.raises(ChronosFormatError, match="codec error"):
        zipnn_decompress_tensor(bad_plane_zstd, "bf16")


def test_types_adapters_safetensors_and_verify_surface(tmp_path: Path) -> None:
    # normalize_tensor_class & StepData helpers
    assert normalize_tensor_class("  Master ") == "master"
    with pytest.raises(ValueError, match="unknown tensor_class"):
        normalize_tensor_class("grad")

    w_arr = np.arange(4, dtype="<f4")
    d_arr = np.array([0x3F80, 0x4000, 0x4040, 0x4080], dtype="<u2")
    t_master = TensorOutput("w", "master", "f32", (4,), w_arr)
    t_derived = TensorOutput("w", "derived", "bf16", (4,), d_arr)
    sd = StepData(step_id=7, tensors=[t_master, t_derived], small_records={"r": b"1"})
    assert set(sd.by_class("derived").keys()) == {"w"}
    mixed = sd.as_dict()
    assert set(mixed.keys()) == {"master:w", "derived:w"}
    assert set(sd.as_dict(tensor_class="master").keys()) == {"w"}
    with pytest.raises(KeyError):
        sd.get("missing", "master")

    # TensorOutput.to_torch() including non-writeable & non-contiguous arrays
    ro_arr = w_arr.copy()
    ro_arr.flags.writeable = False
    ro_out = TensorOutput("w", "master", "f32", (4,), ro_arr)
    assert torch.equal(ro_out.to_torch(), torch.from_numpy(w_arr))
    bf16_torch = t_derived.to_torch()
    assert bf16_torch.dtype == torch.bfloat16
    assert torch.equal(bf16_torch.view(torch.uint16), torch.from_numpy(d_arr))

    # TensorInput direct torch.Tensor, bytearray, and negative validations
    t_torch = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, requires_grad=True)
    ti_torch = TensorInput("t", t_torch.T)
    assert ti_torch.shape == (2, 2) and ti_torch.dtype == "f32"
    ti_ba = TensorInput("ba", bytearray(b"\x01\x02"), dtype="u8", shape=(2,))
    assert ti_ba.dtype == "u8"
    with pytest.raises(ValueError, match="cannot be empty"):
        TensorInput("", w_arr)
    with pytest.raises(ValueError, match="unsupported NumPy dtype"):
        TensorInput("c", np.array([1 + 2j], dtype=np.complex64))
    with pytest.raises(ValueError, match="uint16 storage"):
        TensorInput("bf_bad", np.array([1.0], dtype="<f4"), dtype="bf16")
    with pytest.raises(ValueError, match="requires explicit dtype and shape"):
        TensorInput("raw_bad", b"\x00\x01")
    with pytest.raises(TypeError, match="unsupported tensor data type"):
        TensorInput("obj_bad", object())

    # adapters: non-contiguous, multi-dtype roundtrip, unsupported dtype, filtered read
    with pytest.raises(ValueError, match="unsupported torch.dtype"):
        adapters.from_torch_tensor("c", torch.zeros(2, dtype=torch.complex64))

    s_adapt = SeriesStore.create(tmp_path / "adapt_store", segment_steps=4)
    multi_torch = {
        "f16": torch.tensor([1.0, -2.5], dtype=torch.float16),
        "f64": torch.tensor([1e-100, -1e100], dtype=torch.float64),
        "i8": torch.tensor([-5, 7], dtype=torch.int8),
        "u8": torch.tensor([0, 255], dtype=torch.uint8),
        "i16": torch.tensor([-1000, 1000], dtype=torch.int16),
        "i32": torch.tensor([-100000, 100000], dtype=torch.int32),
        "i64": torch.tensor([-(1 << 40), 1 << 40], dtype=torch.int64),
        "flag": torch.tensor([True, False], dtype=torch.bool),
    }
    adapters.ingest_torch_checkpoint(s_adapt, 0, multi_torch, default_tensor_class="buffer")
    got_buf, _ = adapters.read_torch_checkpoint(s_adapt, 0, tensor_class="buffer")
    assert set(got_buf.keys()) == set(multi_torch.keys())
    for k, v in multi_torch.items():
        assert torch.equal(got_buf[k], v)

    # io_safetensors: default_class_resolver, filtered export, empty dir, metadata, malformed files
    assert io_safetensors.default_class_resolver("master:w") == "master"
    assert io_safetensors.default_class_resolver("derived:w") == "derived"
    assert io_safetensors.default_class_resolver("m:w") == "m"
    assert io_safetensors.default_class_resolver("layer.exp_avg") == "m"
    assert io_safetensors.default_class_resolver("v:w") == "v"
    assert io_safetensors.default_class_resolver("layer.exp_avg_sq") == "v"
    assert io_safetensors.default_class_resolver("buffer:x") == "buffer"
    assert io_safetensors.default_class_resolver("buffer.x") == "buffer"
    assert io_safetensors.default_class_resolver("x.buffer") == "buffer"

    st_file = tmp_path / "single.safetensors"
    io_safetensors.write_safetensors_raw(
        st_file,
        {"w": t_master, "m.w": TensorInput("w", w_arr + 1, tensor_class="m")},
        metadata={"epoch": "3"},
    )
    s_st = SeriesStore.create(tmp_path / "st_single")
    io_safetensors.ingest_safetensors_file(s_st, 0, st_file, small_records={"extra": b"ok"})
    sd_st = s_st.read_step(0)
    assert sd_st.small_records["extra"] == b"ok"
    assert json.loads(sd_st.small_records["__safetensors_metadata__"]) == {"epoch": "3"}

    exp_master = io_safetensors.export_step_to_safetensors(
        s_st, 0, tmp_path / "exp_master.safetensors", tensor_class="master"
    )
    with safe_open(str(exp_master), framework="pt", device="cpu") as sf:
        assert list(sf.keys()) == ["w"]

    empty_dir = tmp_path / "empty_st_dir"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="no files matching"):
        io_safetensors.ingest_safetensors_dir(s_st, empty_dir, pattern="*.safetensors")

    with pytest.raises(TypeError, match="unsupported tensor object"):
        io_safetensors.write_safetensors_raw(tmp_path / "bad.safetensors", {"a": object()})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="unsupported dtype"):
        io_safetensors.write_safetensors_raw(
            tmp_path / "bad_dt.safetensors",
            {"a": TensorOutput("a", "master", "complex64", (1,), np.zeros(1, dtype=np.float32))},
        )

    # Extra malformed safetensors parser cases
    zero_hdr = tmp_path / "zero_hdr.safetensors"
    zero_hdr.write_bytes(struct.pack("<Q", 0) + b"{}")
    with pytest.raises(ValueError, match="invalid safetensors header length"):
        io_safetensors.read_safetensors_raw(zero_hdr)

    bad_utf8 = tmp_path / "bad_utf8.safetensors"
    bad_utf8.write_bytes(struct.pack("<Q", 4) + b"\xff\xfe\xfd\xfc")
    with pytest.raises(ValueError, match="invalid safetensors UTF-8/JSON"):
        io_safetensors.read_safetensors_raw(bad_utf8)

    def write_hdr(name: str, obj: object, body: bytes = b"") -> Path:
        hb = json.dumps(obj).encode("utf-8")
        p = tmp_path / name
        p.write_bytes(struct.pack("<Q", len(hb)) + hb + body)
        return p

    with pytest.raises(ValueError, match="missing required keys"):
        io_safetensors.read_safetensors_raw(write_hdr("missing_k.safetensors", {"a": {"dtype": "F32"}}))
    with pytest.raises(ValueError, match="unsupported safetensors dtype"):
        io_safetensors.read_safetensors_raw(
            write_hdr("bad_st_dt.safetensors", {"a": {"dtype": "C64", "shape": [1], "data_offsets": [0, 8]}}, b"\x00" * 8)
        )
    with pytest.raises(ValueError, match="invalid safetensors shape"):
        io_safetensors.read_safetensors_raw(
            write_hdr("bool_shape.safetensors", {"a": {"dtype": "F32", "shape": [True], "data_offsets": [0, 4]}}, b"\x00" * 4)
        )
    with pytest.raises(ValueError, match="byte length"):
        io_safetensors.read_safetensors_raw(
            write_hdr("len_mismatch.safetensors", {"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}, b"\x00" * 4)
        )

    # verify.assert_steps_bit_exact & verify_series error path
    verify.assert_steps_bit_exact(sd, sd)
    with pytest.raises(AssertionError, match="small_records mismatch"):
        verify.assert_steps_bit_exact(sd, StepData(step_id=7, tensors=sd.tensors, small_records={"r": b"2"}))
    with pytest.raises(AssertionError, match="raw bytes differ"):
        verify.assert_steps_bit_exact(
            sd,
            StepData(
                step_id=7,
                tensors=[TensorOutput("w", "master", "f32", (4,), w_arr + 1), t_derived],
                small_records={"r": b"1"},
            ),
        )
    with pytest.raises(ChronosIoError, match="I/O error"):
        verify.verify_series(tmp_path / "does_not_exist")


def test_store_metrics_immutable_and_tracks_lifecycle(tmp_path: Path) -> None:
    store = SeriesStore.create(tmp_path / "metrics_py", segment_steps=8)
    m0 = store.metrics()
    assert isinstance(m0, StoreMetrics)
    assert m0.steps_ingested == 0
    assert m0.exact_cache_used_bytes == 0
    with pytest.raises(dataclasses.FrozenInstanceError):
        m0.steps_ingested = 99  # type: ignore[misc]

    w = np.linspace(-1.0, 1.0, 256, dtype="<f4")
    store.ingest_step(0, {"w": w}, small_records={"tag": b"v0"})
    store.ingest_step_async(1, {"w": w * 1.0001})
    store.wait_async()
    store.flush()
    _ = store.read_step(1)
    _ = store.read_tensor_slice(1, "w", 0, 64)

    m1 = store.metrics()
    as_dict = m1.as_dict()
    assert set(as_dict.keys()) == {f.name for f in dataclasses.fields(StoreMetrics)}
    assert len(as_dict) == 19
    assert m1.steps_ingested == 2
    assert m1.raw_bytes_ingested == 2 * w.nbytes + 2
    assert m1.disk_bytes_written > 0
    assert m1.ingest_time_ns > 0
    assert m1.async_wait_time_ns > 0
    assert m1.flushes == 1
    assert m1.flush_time_ns > 0
    assert m1.blocks_keyframe + m1.blocks_sub_prev + m1.blocks_sub_keyframe == 2
    assert m1.exact_cache_misses >= 1
    assert m1.exact_cache_used_bytes >= w.nbytes
    assert m1.view_cache_used_bytes >= w.nbytes
    assert m1.steps_read == 1
    assert m1.slices_read == 1
    assert m1.blocks_decoded >= 2


def test_p3_read_weights_tensor_class_pushdown_and_no_double_master_decode(tmp_path: Path) -> None:
    store = SeriesStore.create(tmp_path / "p3_pushdown", segment_steps=4)
    for step in (0, 1):
        w_t = torch.linspace(-2.0, 2.0, 64, dtype=torch.float32) + step * 0.25
        d_t = w_t.to(torch.bfloat16)
        other = np.arange(64, dtype="<f4") + step
        buf = np.arange(16, dtype="<i4") + step
        store.ingest_step(
            step,
            [
                TensorInput("w", w_t.numpy(), tensor_class="master"),
                TensorInput("w", d_t.view(torch.uint16).numpy(), tensor_class="derived", dtype="bf16", shape=(64,)),
                TensorInput("other", other, tensor_class="master"),
                TensorInput("w", w_t.numpy() * 0.1, tensor_class="m"),
                TensorInput("w", np.abs(w_t.numpy()) + 1e-4, tensor_class="v"),
                TensorInput("buf", buf, tensor_class="buffer"),
            ],
        )

    assert store.metrics().blocks_derived_rne >= 2

    # 1. Filtered to derived: decodes only 1 Master + 1 Derived = 2 blocks
    b0 = store.metrics().blocks_decoded
    der0 = store.read_weights([0], tensor_class="derived")
    assert store.metrics().blocks_decoded - b0 == 2
    assert set(der0[0].keys()) == {"w"}
    expected_d0 = (torch.linspace(-2.0, 2.0, 64, dtype=torch.float32)).to(torch.bfloat16).view(torch.uint16).numpy()
    assert der0[0]["w"].raw_bytes() == expected_d0.tobytes()

    # 2. Unfiltered read_weights: decodes Master "w" ONCE and shares it with Derived "w" => 4 blocks
    b1 = store.metrics().blocks_decoded
    all0 = store.read_weights([0])
    assert store.metrics().blocks_decoded - b1 == 4
    assert set(all0[0].keys()) == {"master:w", "derived:w", "other", "buf"}

    # 3. Non-weights class returns empty dict with 0 blocks decoded
    b2 = store.metrics().blocks_decoded
    assert store.read_weights([0], tensor_class="m") == {0: {}}
    assert store.metrics().blocks_decoded - b2 == 0

    # 4. Multi-step filtered to derived
    multi = store.read_weights([0, 1], tensor_class="derived")
    assert set(multi.keys()) == {0, 1}
    assert set(multi[0].keys()) == {"w"} and set(multi[1].keys()) == {"w"}
    expected_d1 = (torch.linspace(-2.0, 2.0, 64, dtype=torch.float32) + 0.25).to(torch.bfloat16).view(torch.uint16).numpy()
    assert multi[1]["w"].raw_bytes() == expected_d1.tobytes()


def test_p4_dataclass_compatibility_and_interned_dicts(tmp_path: Path) -> None:
    from chronosdb import AverageReport, PruneReport, RecoveryReport, TensorSpec, TensorSummary

    store_dir = tmp_path / "p4_compat"
    with SeriesStore.create(store_dir, segment_steps=4) as store:
        for step in (0, 1):
            w_t = torch.linspace(-1.0, 1.0, 32, dtype=torch.float32) + step * 0.5
            d_t = w_t.to(torch.bfloat16)
            store.ingest_step(
                step,
                [
                    TensorInput("w", w_t.numpy(), tensor_class="master"),
                    TensorInput("w", d_t.view(torch.uint16).numpy(), tensor_class="derived", dtype="bf16", shape=(32,)),
                    TensorInput("w", w_t.numpy() * 0.1, tensor_class="m"),
                    TensorInput("w", np.abs(w_t.numpy()) + 1e-3, tensor_class="v"),
                ],
                small_records={"meta": b"ok"},
            )
        store.flush()
        step0 = store.read_step(0)
        summary0 = store.read_summary([0])[0]["w"]
        verify_rep = store.verify()
        metrics = store.metrics()
        blocks = store.inspect_blocks()
        views = store.inspect_views()
        breakdown = store.storage_breakdown()
        prune_rep = store.prune_steps([1])
        avg_rep = store.average_steps([1], tmp_path / "p4_avg.safetensors")

    reopened, rec_rep = SeriesStore.open_recover(store_dir)
    try:
        spec = reopened.schema[0]
        vcfg = reopened.view_config
    finally:
        reopened.close()

    for dc_obj in (
        vcfg,
        summary0,
        spec,
        step0.tensors[0],
        step0,
        verify_rep,
        rec_rep,
        prune_rep,
        avg_rep,
        metrics,
    ):
        assert dataclasses.is_dataclass(dc_obj)
        assert isinstance(dataclasses.asdict(dc_obj), dict)

    assert isinstance(summary0, TensorSummary)
    assert isinstance(spec, TensorSpec)
    assert isinstance(step0, StepData)
    assert isinstance(verify_rep, VerifyReport)
    assert isinstance(rec_rep, RecoveryReport)
    assert isinstance(prune_rep, PruneReport)
    assert isinstance(avg_rep, AverageReport)
    assert isinstance(metrics, StoreMetrics)

    assert summary0.p1 <= summary0.p50 <= summary0.p99
    assert summary0.quantile(0.5) == summary0.p50
    nan_sum = TensorSummary(
        step_id=summary0.step_id,
        tensor_name=summary0.tensor_name,
        tensor_id=summary0.tensor_id,
        w_norm=float("nan"),
        m_norm=summary0.m_norm,
        m_absmax=summary0.m_absmax,
        v_min=summary0.v_min,
        v_max=summary0.v_max,
        v_hist=summary0.v_hist.copy(),
        v_zeros=summary0.v_zeros,
        upd_norm=summary0.upd_norm,
        upd_ref_step=summary0.upd_ref_step,
        upd_ratio=summary0.upd_ratio,
        nonfinite=summary0.nonfinite,
        has_neg_v=summary0.has_neg_v,
    )
    assert nan_sum == nan_sum
    assert len(blocks) > 0 and all("tensor_class" in b and "pred_mode" in b for b in blocks)
    assert len(views) > 0 and all("is_keyframe" in v for v in views)
    assert breakdown["total_bytes"] > 0


def test_u3_pathlike_core_and_warning_propagation_on_reads(tmp_path: Path) -> None:
    core_dir = tmp_path / "u3_pathlike"
    raw = PySeriesStore.create(core_dir)
    arr = np.arange(8, dtype="<f4")
    raw.ingest_step(0, [("w", "master", "f32", [8], arr)], None)
    raw.close()

    reopened_raw = PySeriesStore.open(core_dir)
    assert reopened_raw.step_ids() == [0]
    reopened_raw.close()

    recovered_raw, rep = PySeriesStore.open_recover(core_dir)
    assert rep["used_prev_manifest"] is False
    avg_path = tmp_path / "u3_avg.safetensors"
    avg_rep = recovered_raw.average_steps([0], avg_path, tensor_class="master")
    assert avg_rep["n_steps"] == 1 and avg_path.exists()
    recovered_raw.close()

    # Async warning (ChronosConfigWarning) is emitted on read_step() without prior wait_async(),
    # with filename pointing to this test file (skip_file_prefixes skips chronosdb package).
    bf16_arr = np.array([0x3F80, 0x4000, 0x4040, 0x4080], dtype="<u2")
    s_read = SeriesStore.create(
        tmp_path / "u3_warn_read",
        view=ViewConfig(block_elems=4, dtypes=("f32", "bf16")),
    )
    try:
        s_read.ingest_step_async(
            0,
            [TensorInput("w", bf16_arr, tensor_class="master", dtype="bf16", shape=(4,))],
        )
        with pytest.warns(chronosdb.ChronosConfigWarning, match="view_enabled_for_low_precision") as rec:
            step_data = s_read.read_step(0)
        assert step_data.get("w").raw_bytes() == bf16_arr.tobytes()
        assert Path(rec[0].filename).resolve() == Path(__file__).resolve()
    finally:
        s_read.close()

    s_verify = SeriesStore.create(
        tmp_path / "u3_warn_verify",
        view=ViewConfig(block_elems=4, dtypes=("f32", "bf16")),
    )
    try:
        s_verify.ingest_step_async(
            0,
            [TensorInput("w", bf16_arr, tensor_class="master", dtype="bf16", shape=(4,))],
        )
        with pytest.warns(chronosdb.ChronosConfigWarning, match="view_enabled_for_low_precision") as rec2:
            vrep = s_verify.verify()
        assert vrep.n_steps == 1
        assert Path(rec2[0].filename).resolve() == Path(__file__).resolve()
    finally:
        s_verify.close()
