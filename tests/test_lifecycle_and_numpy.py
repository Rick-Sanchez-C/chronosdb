"""End-to-end NumPy dtype, unified segment, View, Summary, schema evolution, and crash recovery tests."""

from __future__ import annotations

import shutil
import struct
import warnings
from pathlib import Path

import numpy as np
import pytest

import chronosdb
from chronosdb import (
    SeriesStore,
    TensorInput,
    TensorSpec,
    TensorSummary,
    ViewConfig,
    verify,
)


def test_all_dtypes_empty_tensor_and_dynamic_schema_evolution(tmp_path: Path) -> None:
    series_dir = tmp_path / "all_dtypes"
    schema = [
        TensorSpec("w_f32", "master", "f32", (2, 4)),
        TensorSpec("w_bf16", "buffer", "bf16", (4,)),
        TensorSpec("w_f16", "buffer", "f16", (4,)),
        TensorSpec("w_f64", "master", "f64", (2,)),
        TensorSpec("w_i8", "buffer", "i8", (4,)),
        TensorSpec("w_u8", "buffer", "u8", (4,)),
        TensorSpec("w_i16", "buffer", "i16", (3,)),
        TensorSpec("w_u16", "buffer", "u16", (3,)),
        TensorSpec("w_i32", "buffer", "i32", (3,)),
        TensorSpec("w_u32", "buffer", "u32", (3,)),
        TensorSpec("w_i64", "buffer", "i64", (2,)),
        TensorSpec("w_u64", "buffer", "u64", (2,)),
        TensorSpec("w_bool", "buffer", "bool", (4,)),
        TensorSpec("w_empty", "buffer", "f32", (0,)),
        TensorSpec("w_scalar", "buffer", "f32", ()),
        TensorSpec("w_mv", "buffer", "u8", (4,)),
    ]
    store = SeriesStore.create(series_dir, schema=schema, segment_steps=4, max_chain_depth=4)
    assert [(s.name, s.tensor_class, s.dtype, s.shape) for s in store.schema] == [
        (s.name, s.tensor_class, s.dtype, s.shape) for s in schema
    ]

    bf16_bits = np.array([0x3F80, 0x8000, 0x7FC1, 0xFFFF], dtype="<u2")
    scalar_arr = np.array(3.25, dtype="<f4")
    mv_src = bytearray(b"\x10\x20\x30\x40")
    tensors = [
        TensorInput("w_f32", np.arange(8, dtype="<f4").reshape(2, 4)),
        TensorInput("w_bf16", bf16_bits, tensor_class="buffer", dtype="bf16", shape=(4,)),
        TensorInput("w_f16", np.array([1.0, -2.5, 0.0, 65504.0], dtype="<f2"), tensor_class="buffer"),
        TensorInput("w_f64", np.array([1e-300, -1e100], dtype="<f8")),
        TensorInput("w_i8", np.array([-128, -1, 0, 127], dtype="|i1"), tensor_class="buffer"),
        TensorInput("w_u8", np.array([0, 1, 128, 255], dtype="|u1"), tensor_class="buffer"),
        TensorInput("w_i16", np.array([-32768, 0, 32767], dtype="<i2"), tensor_class="buffer"),
        TensorInput("w_u16", np.array([0, 123, 65535], dtype="<u2"), tensor_class="buffer"),
        TensorInput("w_i32", np.array([-2_000_000, 0, 2_000_000], dtype="<i4"), tensor_class="buffer"),
        TensorInput("w_u32", np.array([0, 42, 4_000_000_000], dtype="<u4"), tensor_class="buffer"),
        TensorInput("w_i64", np.array([-(1 << 62), 1 << 62], dtype="<i8"), tensor_class="buffer"),
        TensorInput("w_u64", np.array([0, (1 << 64) - 1], dtype="<u8"), tensor_class="buffer"),
        TensorInput("w_bool", np.array([True, False, True, False], dtype="|b1"), tensor_class="buffer"),
        TensorInput("w_empty", np.zeros((0,), dtype="<f4"), tensor_class="buffer"),
        TensorInput("w_scalar", scalar_arr, tensor_class="buffer"),
        TensorInput("w_mv", memoryview(mv_src), tensor_class="buffer", dtype="u8", shape=(4,)),
    ]
    store.ingest_step(0, tensors, small_records={"cfg": b'{"lr":1e-3}', "ba": bytearray(b"xyz")})

    # Dynamic schema evolution in v2: changing w_f32 dtype/shape registers a new tensor_id cleanly
    w_evolved = np.arange(12, dtype="<f8").reshape(3, 4)
    store.ingest_step(1, [TensorInput("w_f32", w_evolved)])

    def verify_store_contents(s: SeriesStore) -> None:
        step0 = s.read_step(0)
        assert step0.small_records == {"cfg": b'{"lr":1e-3}', "ba": b"xyz"}
        for orig in tensors:
            got = step0.get(orig.name, orig.tensor_class)
            assert got.dtype == orig.dtype
            assert got.shape == orig.shape
            expected_b = (
                bytes(orig.data)
                if isinstance(orig.data, (bytes, bytearray))
                else orig.data.tobytes(order="C")
            )
            assert got.raw_bytes() == expected_b
        assert step0.get("w_scalar", "buffer").array.shape == ()
        assert step0.get("w_bf16", "buffer").array.dtype == np.uint16
        assert step0.get("w_bf16", "buffer").raw_bytes() == bf16_bits.tobytes()

        step1 = s.read_step(1)
        assert step1.get("w_f32").dtype == "f64"
        assert step1.get("w_f32").shape == (3, 4)
        assert np.array_equal(step1.get("w_f32").array, w_evolved)
        # Only w_f32 at step 0 is float32 Master -> 1 summary + 1 view; f64 Master has no view/summary
        rep = s.verify()
        assert rep.n_steps == 2
        assert rep.verified_summaries == 1
        assert rep.verified_views == 1
        assert rep.verified_blocks == len(tensors) + 1
        assert rep.verified_smalls == 2

    del store
    reopened = SeriesStore.open(series_dir)
    assert reopened.segment_ids == []
    assert reopened.wal_step_ids == [0, 1]
    verify_store_contents(reopened)

    # Flush to segment 0, reopen, and verify all 16 dtypes/shapes bit-exact from segment
    flush_meta = reopened.flush()
    assert flush_meta is not None and flush_meta["segment_id"] == 0
    del reopened

    seg_store = SeriesStore.open(series_dir)
    assert seg_store.segment_ids == [0]
    assert seg_store.wal_step_ids == []
    verify_store_contents(seg_store)


def test_unified_segments_view_summary_reopen_and_section_isolation(tmp_path: Path) -> None:
    series_dir = tmp_path / "unified_v2"
    vcfg = ViewConfig(block_elems=256, view_keyframe=4, tau_f32=1e-3)
    store = SeriesStore.create(
        series_dir,
        segment_steps=4,
        max_chain_depth=8,
        exact_zstd_level=3,
        view=vcfg,
    )
    assert store.view_config.block_elems == 256
    assert store.view_config.tau_bf16 == pytest.approx(5e-3)

    expected_raw: dict[int, dict[tuple[str, str], bytes]] = {}
    for step in range(6):
        base = 1.0 + step * 1e-4
        w = (base + np.arange(1024, dtype="<f4") * 1e-3).reshape(32, 32)
        m = (np.arange(1024, dtype="<f4") * 1e-5 + step * 1e-6).reshape(32, 32)
        v = (np.arange(1024, dtype="<f4") * 1e-6 + 1e-4).reshape(32, 32)
        buf = np.array([step, step + 1], dtype="<i8")
        store.ingest_step(
            step,
            [
                TensorInput("layer.weight", w, tensor_class="master"),
                TensorInput("layer.weight", m, tensor_class="m"),
                TensorInput("layer.weight", v, tensor_class="v"),
                TensorInput("rng_step", buf, tensor_class="buffer"),
            ],
            small_records={"loss": f"{1.0 / (step + 1):.4f}".encode()},
        )
        expected_raw[step] = {
            ("layer.weight", "master"): w.tobytes(),
            ("layer.weight", "m"): m.tobytes(),
            ("layer.weight", "v"): v.tobytes(),
            ("rng_step", "buffer"): buf.tobytes(),
        }

    # Steps 0..3 auto-flushed to segment 0; steps 4..5 in WAL
    assert store.segment_ids == [0]
    assert store.wal_step_ids == [4, 5]

    # Reopen and append sparse step 10 without any stage conversion!
    del store
    reopened = SeriesStore.open(series_dir)
    assert reopened.step_ids == [0, 1, 2, 3, 4, 5]
    w10 = (1.0 + 10 * 1e-4 + np.arange(1024, dtype="<f4") * 1e-3).reshape(32, 32)
    reopened.ingest_step(10, [TensorInput("layer.weight", w10, tensor_class="master")])
    reopened.flush()
    del reopened

    final_ro = SeriesStore.open(series_dir)
    assert final_ro.segment_ids == [0, 1]
    assert final_ro.wal_step_ids == []
    assert final_ro.step_ids == [0, 1, 2, 3, 4, 5, 10]
    assert verify.verify_series(series_dir).n_steps == 7

    # Exact reads
    for step in range(6):
        sdata = final_ro.read_step(step)
        for (name, tc), raw in expected_raw[step].items():
            assert sdata.get(name, tc).raw_bytes() == raw
    assert final_ro.read_weights([1, 5, 10])[10]["layer.weight"].raw_bytes() == w10.tobytes()
    assert final_ro.read_tensor_trajectory("layer.weight", step_ids=[2], tensor_class="m")[2].raw_bytes() == expected_raw[2][("layer.weight", "m")]

    # View reads (always float32, post-open step 10 is keyframe) + numerical fidelity vs tau_f32
    views = final_ro.read_view()
    assert set(views.keys()) == {0, 1, 2, 3, 4, 5, 10}
    assert views[10]["layer.weight"].dtype == np.float32
    assert views[10]["layer.weight"].shape == (32, 32)
    expected_w_by_step = {
        step: np.frombuffer(expected_raw[step][("layer.weight", "master")], dtype="<f4").reshape(32, 32)
        for step in range(6)
    }
    expected_w_by_step[10] = w10
    for sid, exact_w in expected_w_by_step.items():
        v_arr = views[sid]["layer.weight"]
        exact_f64 = exact_w.astype(np.float64).ravel()
        v_f64 = v_arr.astype(np.float64).ravel()
        rel_l2 = float(np.linalg.norm(v_f64 - exact_f64) / max(np.linalg.norm(exact_f64), 1e-12))
        cos_sim = float(np.dot(v_f64, exact_f64) / (np.linalg.norm(v_f64) * np.linalg.norm(exact_f64)))
        assert rel_l2 <= 1e-3, f"step {sid} view rel_l2={rel_l2} exceeded tau_f32=1e-3"
        assert cos_sim > 0.9999
    vmeta = {row["step_id"]: row for row in final_ro.inspect_views()}
    assert vmeta[0]["is_keyframe"] is True
    assert vmeta[4]["is_keyframe"] is True
    assert vmeta[10]["is_keyframe"] is True

    # Summary reads + exact fp64 numerical verification + NaN-aware equality
    sums = final_ro.read_summary()
    w0 = expected_w_by_step[0].astype(np.float64)
    m0 = np.frombuffer(expected_raw[0][("layer.weight", "m")], dtype="<f4").astype(np.float64)
    v0 = np.frombuffer(expected_raw[0][("layer.weight", "v")], dtype="<f4").astype(np.float64)
    assert sums[0]["layer.weight"].w_norm == pytest.approx(float(np.linalg.norm(w0)), rel=1e-6)
    assert sums[0]["layer.weight"].m_norm == pytest.approx(float(np.linalg.norm(m0)), rel=1e-6)
    assert sums[0]["layer.weight"].m_absmax == pytest.approx(float(np.max(np.abs(m0))), rel=1e-6)
    assert sums[0]["layer.weight"].v_min == pytest.approx(float(np.min(v0)), rel=1e-6)
    assert sums[0]["layer.weight"].v_max == pytest.approx(float(np.max(v0)), rel=1e-6)
    assert sums[0]["layer.weight"].upd_ref_step is None
    assert sums[0]["layer.weight"].has_m is True
    assert sums[0]["layer.weight"].has_v is True
    assert np.isfinite(sums[0]["layer.weight"].p1)
    assert np.isfinite(sums[0]["layer.weight"].p50)
    assert np.isfinite(sums[0]["layer.weight"].p99)

    w4 = expected_w_by_step[4].astype(np.float64)
    w5 = expected_w_by_step[5].astype(np.float64)
    exp_upd_norm = float(np.linalg.norm(w5 - w4))
    exp_upd_ratio = exp_upd_norm / max(float(np.linalg.norm(w5)), 1e-12)
    assert sums[5]["layer.weight"].upd_ref_step == 4
    assert sums[5]["layer.weight"].upd_norm == pytest.approx(exp_upd_norm, rel=1e-6)
    assert sums[5]["layer.weight"].upd_ratio == pytest.approx(exp_upd_ratio, rel=1e-6)

    assert sums[10]["layer.weight"].upd_ref_step == 0
    assert sums[10]["layer.weight"].has_m is False
    assert sums[10]["layer.weight"].has_v is False
    assert np.isnan(sums[10]["layer.weight"].m_absmax)
    # NaN == NaN equality check on TensorSummary (`PB-v2-02`)
    sums_again = final_ro.read_summary([10])
    assert sums[10]["layer.weight"] == sums_again[10]["layer.weight"]

    bd = final_ro.storage_breakdown()
    assert bd["summary_bytes"] > 0 and bd["view_bytes"] > 0 and bd["weights_bytes"] > 0
    del final_ro

    # Physical section isolation (`US-04`): parse CKSG index spans in s000000.seg
    seg0_bytes = (series_dir / "s000000.seg").read_bytes()
    idx_off, idx_comp_len = struct.unpack_from("<QQ", seg0_bytes[-64:], 16)
    idx_raw = chronosdb.zstd_decompress(seg0_bytes[idx_off : idx_off + idx_comp_len])
    section_spans = [struct.unpack_from("<QQ", idx_raw, i * 16) for i in range(5)]
    sec_wts_off, sec_wts_len = section_spans[1]
    sec_opt_off, sec_opt_len = section_spans[2]
    assert sec_wts_len > 0 and sec_opt_len > 0

    # Zero SEC_OPTIMIZER -> read_weights, read_view, read_summary succeed; read_step fails
    iso_opt_dir = tmp_path / "iso_opt"
    shutil.copytree(series_dir, iso_opt_dir)
    opt_buf = bytearray((iso_opt_dir / "s000000.seg").read_bytes())
    opt_buf[sec_opt_off : sec_opt_off + sec_opt_len] = b"\x00" * sec_opt_len
    (iso_opt_dir / "s000000.seg").write_bytes(opt_buf)
    iso_opt = SeriesStore.open(iso_opt_dir)
    assert iso_opt.read_weights([0, 3])[0]["layer.weight"].raw_bytes() == expected_raw[0][("layer.weight", "master")]
    assert len(iso_opt.read_view([0, 3])) == 2
    assert len(iso_opt.read_summary([0, 3])) == 2
    with pytest.raises((chronosdb.ChronosCorruptionError, chronosdb.ChronosFormatError), match="CRC32C|invalid magic bytes"):
        iso_opt.read_step(0)

    # Zero SEC_WEIGHTS -> read_view and read_summary still succeed; read_weights fails
    iso_wts_dir = tmp_path / "iso_wts"
    shutil.copytree(series_dir, iso_wts_dir)
    wts_buf = bytearray((iso_wts_dir / "s000000.seg").read_bytes())
    wts_buf[sec_wts_off : sec_wts_off + sec_wts_len] = b"\x00" * sec_wts_len
    (iso_wts_dir / "s000000.seg").write_bytes(wts_buf)
    iso_wts = SeriesStore.open(iso_wts_dir)
    assert len(iso_wts.read_view([0, 3])) == 2
    assert len(iso_wts.read_summary([0, 3])) == 2
    with pytest.raises((chronosdb.ChronosCorruptionError, chronosdb.ChronosFormatError), match="CRC32C|invalid magic bytes"):
        iso_wts.read_weights([0])


def test_summary_nan_equality_and_quantiles_unit() -> None:
    hist = np.zeros(64, dtype=np.uint32)
    hist[0] = 2
    hist[10] = 3
    s1 = TensorSummary(
        step_id=1,
        tensor_name="w",
        tensor_id=0,
        w_norm=1.0,
        m_norm=float("nan"),
        m_absmax=float("nan"),
        v_min=0.0,
        v_max=1.0,
        v_hist=hist.copy(),
        v_zeros=5,
        upd_norm=float("nan"),
        upd_ref_step=None,
        upd_ratio=float("nan"),
        nonfinite=0,
        has_neg_v=False,
        has_m=False,
        has_v=True,
        has_upd_ref=False,
    )
    s2 = TensorSummary(
        step_id=1,
        tensor_name="w",
        tensor_id=0,
        w_norm=1.0,
        m_norm=float("nan"),
        m_absmax=float("nan"),
        v_min=0.0,
        v_max=1.0,
        v_hist=hist.copy(),
        v_zeros=5,
        upd_norm=float("nan"),
        upd_ref_step=None,
        upd_ratio=float("nan"),
        nonfinite=0,
        has_neg_v=False,
        has_m=False,
        has_v=True,
        has_upd_ref=False,
    )
    assert s1 == s2
    assert s1 != "not a summary"
    assert s1 != TensorSummary(
        step_id=1,
        tensor_name="w",
        tensor_id=0,
        w_norm=2.0,
        m_norm=float("nan"),
        m_absmax=float("nan"),
        v_min=0.0,
        v_max=1.0,
        v_hist=hist.copy(),
        v_zeros=5,
        upd_norm=float("nan"),
        upd_ref_step=None,
        upd_ratio=float("nan"),
        nonfinite=0,
        has_neg_v=False,
        has_m=False,
        has_v=True,
        has_upd_ref=False,
    )
    assert s1 != TensorSummary(
        step_id=1,
        tensor_name="w",
        tensor_id=0,
        w_norm=1.0,
        m_norm=0.0,
        m_absmax=float("nan"),
        v_min=0.0,
        v_max=1.0,
        v_hist=hist.copy(),
        v_zeros=5,
        upd_norm=float("nan"),
        upd_ref_step=None,
        upd_ratio=float("nan"),
        nonfinite=0,
        has_neg_v=False,
        has_m=False,
        has_v=True,
        has_upd_ref=False,
    )
    diff_hist = hist.copy()
    diff_hist[63] = 1
    s_diff_hist = TensorSummary(
        step_id=1,
        tensor_name="w",
        tensor_id=0,
        w_norm=1.0,
        m_norm=float("nan"),
        m_absmax=float("nan"),
        v_min=0.0,
        v_max=1.0,
        v_hist=diff_hist,
        v_zeros=5,
        upd_norm=float("nan"),
        upd_ref_step=None,
        upd_ratio=float("nan"),
        nonfinite=0,
        has_neg_v=False,
        has_m=False,
        has_v=True,
        has_upd_ref=False,
    )
    assert s1 != s_diff_hist
    assert s1.quantile(0.0) == 0.0
    assert s1.p1 == 0.0
    assert s1.p50 == 0.0
    assert s1.p99 == pytest.approx(2.0 ** (10 - 56))
    assert s1.quantile(1.0) == pytest.approx(2.0 ** (10 - 56))
    assert s_diff_hist.quantile(1.0) == pytest.approx(2.0 ** (63 - 56))
    assert np.isnan(s1.quantile(-0.1))
    assert np.isnan(s1.quantile(1.1))
    assert np.isnan(s1.quantile(float("nan")))

    s_no_v = TensorSummary(
        step_id=1,
        tensor_name="w",
        tensor_id=0,
        w_norm=1.0,
        m_norm=0.0,
        m_absmax=0.0,
        v_min=0.0,
        v_max=0.0,
        v_hist=np.zeros(64, dtype=np.uint32),
        v_zeros=0,
        upd_norm=float("nan"),
        upd_ref_step=None,
        upd_ratio=float("nan"),
        nonfinite=0,
        has_neg_v=False,
        has_m=False,
        has_v=False,
        has_upd_ref=False,
    )
    assert np.isnan(s_no_v.quantile(0.5))
    s_empty_v = TensorSummary(
        step_id=1,
        tensor_name="w",
        tensor_id=0,
        w_norm=1.0,
        m_norm=0.0,
        m_absmax=0.0,
        v_min=0.0,
        v_max=0.0,
        v_hist=np.zeros(64, dtype=np.uint32),
        v_zeros=0,
        upd_norm=float("nan"),
        upd_ref_step=None,
        upd_ratio=float("nan"),
        nonfinite=0,
        has_neg_v=False,
        has_m=False,
        has_v=True,
        has_upd_ref=False,
    )
    assert np.isnan(s_empty_v.quantile(0.5))


def test_open_strict_vs_open_recover_wal_truncation(tmp_path: Path) -> None:
    series_dir = tmp_path / "recover_dir"
    store = SeriesStore.create(series_dir, segment_steps=16)
    for step in range(3):
        store.ingest_step(
            step,
            [TensorInput("w", np.full(64, step, dtype="<f4"))],
            small_records={"s": f"step{step}".encode()},
        )
    del store

    wal_path = series_dir / "wal.log"
    # Appending an 84-byte legacy v2 CKBK header must fail strict open with ChronosFormatError
    orig_wal_bytes = wal_path.read_bytes()
    with wal_path.open("ab") as f:
        f.write(b"CKBK\x02\x00\x00\x00\x50\x00\x00\x00" + b"\x00" * 72)
    with pytest.raises(chronosdb.ChronosFormatError, match="unsupported format version: 2"):
        SeriesStore.open(series_dir)

    # Restore valid WAL and append a truncated v3 CKBK header tail (8 bytes < 80-byte header)
    wal_path.write_bytes(orig_wal_bytes + b"CKBK\x03\x00\x00\x00")

    with pytest.raises(chronosdb.ChronosCorruptionError, match="truncated input buffer"):
        SeriesStore.open(series_dir)

    rec_store, report = SeriesStore.open_recover(series_dir)
    assert report.truncated_wal_tail_bytes == 8
    assert report.recovered_wal_steps == 3
    assert rec_store.step_ids == [0, 1, 2]
    assert rec_store.verify().n_steps == 3
    for step in rec_store.step_ids:
        got = rec_store.read_step(step)
        assert got.small_records == {"s": f"step{step}".encode()}
        assert np.array_equal(got.get("w").array, np.full(64, step, dtype="<f4"))
    del rec_store

    # Strict open() must succeed after open_recover() cleaned the truncated WAL tail
    strict_ro = SeriesStore.open(series_dir)
    assert strict_ro.step_ids == [0, 1, 2]
    assert strict_ro.verify().n_steps == 3


def test_auto_cache_warnings_deduplication_and_diagnostics(tmp_path: Path) -> None:
    import warnings

    # 1. Undersized cache + bf16 VIEW + small view cache trigger deduplicated ChronosConfigWarning
    s_under = SeriesStore.create(
        tmp_path / "under",
        max_exact_prev_cache_bytes=48,
        max_view_cache_bytes=32,
        view=ViewConfig(dtypes=("f32", "bf16")),
    )
    w_bf16 = np.arange(16, dtype=np.uint16)
    v_bf16 = np.arange(16, dtype=np.uint16)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for step in range(3):
            s_under.ingest_step(
                step,
                [
                    TensorInput("w", w_bf16, tensor_class="master", dtype="bf16", shape=(16,)),
                    TensorInput("w", v_bf16, tensor_class="v", dtype="bf16", shape=(16,)),
                ],
            )
    codes = [
        w.message.args[0].split("]")[0].lstrip("[")
        for w in caught
        if isinstance(w.message, chronosdb.ChronosConfigWarning)
    ]
    assert codes.count("cache_undersized_for_model") == 1
    assert codes.count("view_enabled_for_low_precision") == 1
    assert codes.count("view_cache_undersized") == 1
    assert len(s_under.diagnostics()) >= 3
    assert {d["code"] for d in s_under.diagnostics()} >= {
        "cache_undersized_for_model",
        "view_enabled_for_low_precision",
        "view_cache_undersized",
    }

    # Shape evolution advances schema_epoch and allows warning once for the new epoch
    with warnings.catch_warnings(record=True) as caught_epoch2:
        warnings.simplefilter("always")
        s_under.ingest_step(
            3,
            [TensorInput("w", np.zeros(32, dtype=np.uint16), tensor_class="master", dtype="bf16", shape=(32,))],
        )
    epoch2_codes = [
        w.message.args[0].split("]")[0].lstrip("[")
        for w in caught_epoch2
        if isinstance(w.message, chronosdb.ChronosConfigWarning)
    ]
    assert "cache_undersized_for_model" in epoch2_codes
    assert any(
        d["code"] == "cache_undersized_for_model" and d["schema_epoch"] > 0
        for d in s_under.diagnostics()
    )

    # 2. Extreme explicit byte cap triggers ResourceWarning (OOM risk)
    with warnings.catch_warnings(record=True) as caught_oom:
        warnings.simplefilter("always")
        s_oom = SeriesStore.create(
            tmp_path / "oom_risk",
            max_exact_prev_cache_bytes=10 * 1024**4,
        )
    assert any(
        issubclass(w.category, ResourceWarning)
        and "cache_oom_risk" in str(w.message)
        for w in caught_oom
    )
    assert any(d["code"] == "cache_oom_risk" and d["severity"] == "resource" for d in s_oom.diagnostics())


def test_p1_zero_copy_view_and_summary_numpy_arrays(tmp_path: Path) -> None:
    store = SeriesStore.create(
        tmp_path / "p1_zero_copy",
        segment_steps=4,
        view=ViewConfig(block_elems=16, dtypes=("f32",)),
    )
    w_0d = np.array(3.25, dtype="<f4")
    w_1d = np.linspace(-1.0, 1.0, 16, dtype="<f4")
    w_2d = np.arange(24, dtype="<f4").reshape(4, 6) * 0.1
    v_2d = np.linspace(1e-4, 1e-2, 24, dtype="<f4").reshape(4, 6)

    store.ingest_step(
        0,
        [
            TensorInput("w0", w_0d),
            TensorInput("w1", w_1d),
            TensorInput("w2", w_2d),
            TensorInput("w2", v_2d, tensor_class="v"),
        ],
    )

    views = store.read_view([0])[0]
    for name, expected in (("w0", w_0d), ("w1", w_1d), ("w2", w_2d)):
        arr = views[name]
        assert arr.dtype == np.float32
        assert arr.shape == expected.shape
        assert arr.flags.c_contiguous is True
        assert arr.flags.writeable is True
        assert np.allclose(arr, expected, atol=2e-3)
        arr[...] = -7.0
        assert np.all(arr == -7.0)

    sums = store.read_summary([0])[0]
    v_hist = sums["w2"].v_hist
    assert v_hist.shape == (64,)
    assert v_hist.dtype == np.uint32
    assert v_hist.flags.c_contiguous is True
    assert v_hist.flags.writeable is True
    assert int(v_hist.sum()) == v_2d.size
    v_hist[0] += 1
    assert int(v_hist.sum()) == v_2d.size + 1


def test_c3_direct_segment_view_enabled_mixed_pybytes_and_derived_bit_exact(tmp_path: Path) -> None:
    import torch

    rng = np.random.default_rng(77)
    n_elems = 32 * 1024  # 128 KiB per f32 tensor -> total > 256 KiB direct threshold
    w0_nd = np.ascontiguousarray(rng.normal(0.0, 0.05, size=n_elems).astype("<f4"))
    w1_bytes = np.ascontiguousarray(rng.normal(0.0, 0.05, size=n_elems).astype("<f4")).tobytes()
    d0_bf16 = torch.from_numpy(w0_nd.copy()).to(torch.bfloat16).view(torch.uint16).numpy()
    w1_nd_view = np.frombuffer(w1_bytes, dtype="<f4")
    d1_bf16 = torch.from_numpy(w1_nd_view.copy()).to(torch.bfloat16).view(torch.uint16).numpy()

    store = SeriesStore.create(
        tmp_path / "c3_direct_view",
        segment_steps=8,
        direct_segment_threshold_bytes=128 * 1024,
        view=ViewConfig(enabled=True, block_elems=4096, dtypes=("f32",)),
    )
    store.ingest_step(
        0,
        [
            TensorInput("w_nd", w0_nd, tensor_class="master"),
            TensorInput("w_nd", d0_bf16, tensor_class="derived", dtype="bf16", shape=(n_elems,)),
            TensorInput("w_bytes", w1_bytes, tensor_class="master", dtype="f32", shape=(n_elems,)),
            TensorInput("w_bytes", d1_bf16, tensor_class="derived", dtype="bf16", shape=(n_elems,)),
        ],
    )
    assert store.segment_ids == [0]
    assert store.wal_step_ids == []

    step0 = store.read_step(0)
    assert step0.get("w_nd", "master").raw_bytes() == w0_nd.tobytes()
    assert step0.get("w_nd", "derived").raw_bytes() == d0_bf16.tobytes()
    assert step0.get("w_bytes", "master").raw_bytes() == w1_bytes
    assert step0.get("w_bytes", "derived").raw_bytes() == d1_bf16.tobytes()

    views = store.read_view([0])[0]
    assert np.allclose(views["w_nd"], w0_nd, atol=2e-3)
    assert np.allclose(views["w_bytes"], w1_nd_view, atol=2e-3)
    sums = store.read_summary([0])[0]
    assert "w_nd" in sums and "w_bytes" in sums
    assert store.verify().n_steps == 1
    store.close()


def test_c4_staging_pool_reuse_cache_coexistence_pressure_relief_and_local_world_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(88)
    n_elems = 16 * 1024  # 64 KiB f32
    w_m = np.ascontiguousarray(rng.normal(0.0, 0.05, size=n_elems).astype("<f4"))
    w_uncached = np.ascontiguousarray(rng.normal(0.0, 0.05, size=n_elems).astype("<f4"))

    # 1. Pool reuse + coexistence with exact_prev_cache (SUB_PREV delta chain) + close() cleanup
    pool_dir = tmp_path / "c4_pool_reuse"
    store = SeriesStore.create(
        pool_dir,
        segment_steps=8,
        max_exact_prev_cache_bytes=128 * 1024,
        async_staging_pool_bytes=512 * 1024,
        async_staging_pressure_relief=False,
        view=ViewConfig(enabled=False),
    )
    store.ingest_step_async(
        0,
        [
            TensorInput("w", w_m, tensor_class="master"),
            TensorInput("m", w_uncached, tensor_class="m"),  # uncached (m_max_chain_depth=0) -> recycles
        ],
    )
    store.wait_async()
    st0 = store.async_staging_pool_stats()
    assert st0["misses"] >= 2
    assert st0["recycled"] >= 1
    assert st0["idle_bytes"] >= w_uncached.nbytes

    store.ingest_step_async(
        1,
        [
            TensorInput("w", w_m + np.float32(1e-4), tensor_class="master"),
            TensorInput("m", w_uncached + np.float32(1e-4), tensor_class="m"),
        ],
    )
    store.wait_async()
    st1 = store.async_staging_pool_stats()
    assert st1["hits"] >= 1
    assert store.metrics().blocks_sub_prev >= 1
    assert store.read_step(0).get("w", "master").raw_bytes() == w_m.tobytes()
    assert store.read_step(1).get("w", "master").raw_bytes() == (w_m + np.float32(1e-4)).tobytes()

    # Oversized tensor falls back cleanly when exceeding max_bytes
    big = np.zeros(256 * 1024, dtype="<f4")  # 1 MiB > 512 KiB pool
    store.ingest_step_async(2, [TensorInput("big", big, tensor_class="m")])
    store.wait_async()
    assert store.read_step(2).get("big", "m").raw_bytes() == big.tobytes()

    store.close()
    assert store.async_staging_pool_stats()["idle_bytes"] == 0

    # Reopen with staging pool enabled works identically
    reopened = SeriesStore.open(pool_dir, async_staging_pool_bytes=256 * 1024)
    assert reopened.async_staging_pool_stats()["max_bytes"] == 256 * 1024
    reopened.close()

    # 2. Memory pressure relief sheds recycled buffers when threshold is triggered
    shed_store = SeriesStore.create(
        tmp_path / "c4_pressure_shed",
        segment_steps=8,
        max_exact_prev_cache_bytes=0,
        async_staging_pool_bytes=512 * 1024,
        async_staging_pressure_relief=True,
        async_staging_min_avail_bytes=1 << 60,
        view=ViewConfig(enabled=False),
    )
    shed_store.ingest_step_async(0, [TensorInput("m", w_uncached, tensor_class="m")])
    shed_store.wait_async()
    shed_stats = shed_store.async_staging_pool_stats()
    assert shed_stats["shed"] >= 1
    assert shed_stats["idle_bytes"] == 0
    assert shed_stats["allocated_bytes"] == 0
    shed_store.close()

    # 3. Static OOM warning respects LOCAL_WORLD_SIZE
    avail = chronosdb._core.available_host_ram_bytes()
    assert avail is not None and avail > 0
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    per_rank = chronosdb._core.available_ram_per_rank_bytes()
    assert per_rank is not None
    assert per_rank == avail // 8
    pool_exceeding_half_rank = (per_rank // 2) + 1024 * 1024
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_store = SeriesStore.create(
            tmp_path / "c4_lws_warn",
            max_exact_prev_cache_bytes=1024,
            async_staging_pool_bytes=pool_exceeding_half_rank,
        )
    assert any(
        issubclass(w.category, ResourceWarning)
        and "staging_pool_oom_risk" in str(w.message)
        and "LOCAL_WORLD_SIZE=8" in str(w.message)
        for w in caught
    )
    assert any(d["code"] == "staging_pool_oom_risk" for d in warn_store.diagnostics())
    warn_store.close()
