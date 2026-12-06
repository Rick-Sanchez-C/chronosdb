"""Bit-exact PyTorch `bfloat16` NaN/-0.0, View `float32`, and `safetensors` roundtrip tests (`PB-v2-03`)."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

import chronosdb
from chronosdb import ChronosIoError, SeriesStore, TensorInput, ViewConfig, adapters, io_safetensors


def test_torch_bfloat16_nan_and_neg_zero_preserved_in_wal_and_segment(tmp_path: Path) -> None:
    series_dir = tmp_path / "torch_bf16_series"
    raw_u16 = torch.tensor(
        [0x0000, 0x8000, 0x0001, 0x7F7F, 0x7F80, 0xFF80, 0x7FC1, 0xFFFF, 0x7F81, 0xFFC3],
        dtype=torch.uint16,
    )
    orig_bf16 = raw_u16.view(torch.bfloat16).reshape(2, 5)
    scalar_bf16 = torch.tensor(0x7FC1, dtype=torch.uint16).view(torch.bfloat16)
    orig_master = torch.tensor(
        [
            [0.0, -0.0, 1e-40, 3.3e38, float("inf")],
            [float("-inf"), float("nan"), -1.5, 0.125, -42.25],
        ],
        dtype=torch.float32,
    )

    expected_steps: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for step in range(4):
        step_master = orig_master if step == 0 else orig_master + step * 0.5
        step_derived = orig_bf16 if step == 0 else (raw_u16 ^ step).view(torch.bfloat16).reshape(2, 5)
        expected_steps[step] = (step_master, step_derived)

    store = SeriesStore.create(
        series_dir,
        segment_steps=4,
        view=ViewConfig(block_elems=16, dtypes=("f32", "bf16")),
    )

    def ingest_one(target_store: SeriesStore, step: int) -> None:
        step_master, step_derived = expected_steps[step]
        adapters.ingest_torch_checkpoint(
            target_store,
            step,
            {
                ("w", "master"): step_master,
                ("w", "derived"): step_derived,
                ("bf16_master", "master"): orig_bf16,
                ("edge_bits", "buffer"): orig_bf16,
                ("scalar_bf16", "buffer"): scalar_bf16,
            },
            small_records={"tag": f"s{step}".encode()},
        )

    def assert_exact(path: Path, step_ids: list[int], expect_segments: list[int]) -> SeriesStore:
        s = SeriesStore.open(path)
        assert s.segment_ids == expect_segments
        assert s.step_ids == step_ids
        for step in step_ids:
            exp_master, exp_derived = expected_steps[step]
            out_tensors, smalls = adapters.read_torch_checkpoint(s, step)
            assert smalls == {"tag": f"s{step}".encode()}
            got_derived = out_tensors[("w", "derived")]
            got_edge = out_tensors["edge_bits"]
            got_scalar = out_tensors["scalar_bf16"]
            got_master = out_tensors[("w", "master")]
            got_bf16_master = out_tensors["bf16_master"]
            assert got_derived.dtype == torch.bfloat16
            assert got_edge.dtype == torch.bfloat16
            assert got_scalar.dtype == torch.bfloat16
            assert got_bf16_master.dtype == torch.bfloat16
            assert got_scalar.shape == ()
            assert int(got_scalar.view(torch.uint16).item()) == 0x7FC1
            assert torch.equal(got_derived.view(torch.uint16), exp_derived.view(torch.uint16))
            assert torch.equal(got_edge.view(torch.uint16), raw_u16.reshape(2, 5))
            assert torch.equal(got_bf16_master.view(torch.uint16), raw_u16.reshape(2, 5))
            assert torch.equal(got_master.view(torch.uint32), exp_master.view(torch.uint32))

            # Verify View always returns float32 and preserves NaN/Inf/sign-of-zero via Raw fallback (`PB-v2-03`)
            v_step = s.read_view([step])[step]["bf16_master"]
            assert v_step.dtype == np.float32
            assert v_step[0, 0] == 0.0 and not np.signbit(v_step[0, 0])
            assert v_step[0, 1] == 0.0 and np.signbit(v_step[0, 1])
            assert np.isposinf(v_step[0, 4])
            assert np.isneginf(v_step[1, 0])
            for col in (1, 2, 3, 4):
                assert np.isnan(v_step[1, col])
        return s

    # Phase 1: Ingest steps 0..2 (stays in WAL, no segment flushed yet) and verify all 3 WAL steps
    for step in range(3):
        ingest_one(store, step)
    assert store.segment_ids == []
    assert store.wal_step_ids == [0, 1, 2]
    del store

    s_wal = assert_exact(series_dir, [0, 1, 2], expect_segments=[])
    assert s_wal.wal_step_ids == [0, 1, 2]
    assert s_wal.verify().n_steps == 3

    # Phase 2: Ingest step 3 -> auto-flushes segment 0, then verify ALL 4 steps bit-exact from segment
    ingest_one(s_wal, 3)
    del s_wal

    s_seg = assert_exact(series_dir, [0, 1, 2, 3], expect_segments=[0])
    assert s_seg.wal_step_ids == []
    assert s_seg.verify().n_steps == 4


def test_safetensors_raw_rejects_malformed_and_overlapping_spans(tmp_path: Path) -> None:
    import json
    import struct

    import pytest

    def write_custom_st(name: str, header_obj: object, body: bytes) -> Path:
        p = tmp_path / name
        hb = json.dumps(header_obj).encode("utf-8")
        p.write_bytes(struct.pack("<Q", len(hb)) + hb + body)
        return p

    trunc = tmp_path / "trunc.safetensors"
    trunc.write_bytes(b"\x00\x00\x00")
    with pytest.raises(ValueError, match="truncated"):
        io_safetensors.read_safetensors_raw(trunc)

    hdr_overflow = tmp_path / "overflow.safetensors"
    hdr_overflow.write_bytes(struct.pack("<Q", 4096) + b"{}")
    with pytest.raises(ValueError, match="overflows"):
        io_safetensors.read_safetensors_raw(hdr_overflow)

    with pytest.raises(ValueError, match="JSON object"):
        io_safetensors.read_safetensors_raw(write_custom_st("nondict.safetensors", [1, 2], b""))

    with pytest.raises(ValueError, match="shape"):
        io_safetensors.read_safetensors_raw(
            write_custom_st(
                "negdim.safetensors",
                {"a": {"dtype": "F32", "shape": [-1], "data_offsets": [0, 0]}},
                b"",
            )
        )

    with pytest.raises(ValueError, match="data_offsets"):
        io_safetensors.read_safetensors_raw(
            write_custom_st(
                "offset_oob.safetensors",
                {"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 32]}},
                b"\x00" * 16,
            )
        )

    with pytest.raises(ValueError, match="overlapping"):
        io_safetensors.read_safetensors_raw(
            write_custom_st(
                "overlap.safetensors",
                {
                    "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                    "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
                },
                b"\x00" * 12,
            )
        )


def test_safetensors_dir_ingest_and_bit_exact_export(tmp_path: Path) -> None:
    st_in = tmp_path / "st_in"
    st_in.mkdir()
    series_dir = tmp_path / "st_series"
    st_out = tmp_path / "st_out"

    orig_records: dict[int, dict[str, torch.Tensor]] = {}
    special_bf16 = torch.tensor(
        [0x8000, 0x7FC1, 0xFFFF, 0x0001, 0x7F80, 0xFF80],
        dtype=torch.uint16,
    ).view(torch.bfloat16)

    for step in range(3):
        tensors = {
            "attn.weight": torch.arange(16, dtype=torch.float32).reshape(4, 4) + step,
            "m.attn.weight": torch.full((4, 4), float(step) * 0.1, dtype=torch.float32),
            "v.attn.weight": torch.full((4, 4), 1e-4 + step * 1e-5, dtype=torch.float32),
            "derived.attn.bf16": (special_bf16.view(torch.uint16) ^ step).view(torch.bfloat16),
        }
        save_file(tensors, str(st_in / f"step_{step:04d}.safetensors"), metadata={"step": str(step)})
        orig_records[step] = tensors

    store = SeriesStore.create(series_dir, segment_steps=4)
    ingested_steps = io_safetensors.ingest_safetensors_dir(store, st_in)
    assert ingested_steps == [0, 1, 2]
    store.flush()
    del store

    reopened = SeriesStore.open(series_dir)
    for step in ingested_steps:
        step_data = reopened.read_step(step)
        assert "__safetensors_metadata__" in step_data.small_records
        assert b'"step"' in step_data.small_records["__safetensors_metadata__"]
        exported = io_safetensors.export_step_to_safetensors(
            reopened, step, st_out / f"exported_{step:04d}.safetensors"
        )
        with safe_open(str(exported), framework="pt", device="cpu") as sf:
            assert set(sf.keys()) == set(orig_records[step].keys())
            for name, orig_t in orig_records[step].items():
                got_t = sf.get_tensor(name)
                assert got_t.dtype == orig_t.dtype
                if orig_t.dtype == torch.bfloat16:
                    assert torch.equal(got_t.view(torch.uint16), orig_t.view(torch.uint16))
                else:
                    assert torch.equal(got_t.view(torch.uint32), orig_t.view(torch.uint32))


def test_default_view_config_skips_bf16_master_views(tmp_path: Path) -> None:
    series_dir = tmp_path / "bf16_default_view"
    store = SeriesStore.create(series_dir, segment_steps=4)
    assert store.view_config.dtypes == ("f32",)

    w = torch.randn(64, dtype=torch.bfloat16)
    m = torch.randn(64, dtype=torch.bfloat16) * 1e-2
    v = torch.rand(64, dtype=torch.bfloat16) * 1e-4
    adapters.ingest_torch_checkpoint(
        store,
        0,
        {("w", "master"): w, ("w", "m"): m, ("w", "v"): v},
    )
    store.flush()
    bd = store.storage_breakdown()
    assert bd["view_bytes"] == 0
    assert bd["summary_bytes"] > 0
    assert store.read_view([0])[0] == {}
    got, _ = adapters.read_torch_checkpoint(store, 0)
    assert torch.equal(got[("w", "master")].view(torch.uint16), w.view(torch.uint16))


def test_async_torch_ingest_inplace_overwrite_and_error_propagation(tmp_path: Path) -> None:
    import pytest

    from chronosdb import ChronosStateError

    series_dir = tmp_path / "async_torch"
    store = SeriesStore.create(series_dir, segment_steps=4)

    expected_bits: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    w = torch.randn(1024, dtype=torch.bfloat16)
    v = torch.rand(1024, dtype=torch.bfloat16) * 1e-4

    for step in range(4):
        w_snap = w.clone()
        v_snap = v.clone()
        expected_bits[step] = (w_snap.view(torch.uint16), v_snap.view(torch.uint16))
        adapters.ingest_torch_checkpoint_async(
            store,
            step,
            {("w", "master"): w, ("w", "v"): v},
        )
        # Immediate in-place mutation simulates optimizer.step() overwriting tensors on next batch
        w.zero_()
        v.zero_()
        w.add_(torch.randn(1024, dtype=torch.bfloat16))
        v.add_(torch.rand(1024, dtype=torch.bfloat16) * 1e-4)

    # Duplicate step_id submitted async must surface on wait_async()
    adapters.ingest_torch_checkpoint_async(
        store,
        3,
        {("w", "master"): w, ("w", "v"): v},
    )
    with pytest.raises(ChronosStateError, match="already exists"):
        store.wait_async()

    # Subsequent ingest_step_async must also surface any pending prior async error before snapshotting
    adapters.ingest_torch_checkpoint_async(
        store,
        3,
        {("w", "master"): w, ("w", "v"): v},
    )
    with pytest.raises(ChronosStateError, match="already exists"):
        adapters.ingest_torch_checkpoint_async(
            store,
            4,
            {("w", "master"): w, ("w", "v"): v},
        )
    assert store.step_ids == [0, 1, 2, 3]

    store.flush()
    del store

    reopened = SeriesStore.open(series_dir)
    assert reopened.step_ids == [0, 1, 2, 3]
    assert reopened.verify().n_steps == 4
    for step, (exp_w_u16, exp_v_u16) in expected_bits.items():
        got, _ = adapters.read_torch_checkpoint(reopened, step)
        assert torch.equal(got[("w", "master")].view(torch.uint16), exp_w_u16)
        assert torch.equal(got[("w", "v")].view(torch.uint16), exp_v_u16)


def test_p6_safetensors_zero_copy_export_fast_path_and_adapters_endianness(tmp_path: Path) -> None:
    from chronosdb.types import TensorInput, TensorOutput

    # 1. write_safetensors_raw roundtrip across all buffer types & edge shapes
    contig_f32 = np.arange(6, dtype="<f4").reshape(2, 3)
    non_contig_f32 = np.arange(6, dtype="<f4").reshape(3, 2).T
    bf16_u2 = np.array([0x3F80, 0x8000, 0x7FC1, 0xFFFF], dtype="<u2")
    raw_bytes = b"\x01\x02\x03\x04"
    raw_ba = bytearray(b"\x0a\x0b\x0c\x0d")
    mv_contig = memoryview(np.arange(6, dtype="<i4").reshape(2, 3))
    mv_non_contig = memoryview(np.arange(6, dtype="<i4").reshape(3, 2).T)
    scalar_f32 = np.array(2.5, dtype="<f4")
    empty_2d = np.zeros((0, 4), dtype="<f4")

    st_path = tmp_path / "p6_roundtrip.safetensors"
    io_safetensors.write_safetensors_raw(
        st_path,
        {
            "contig": TensorInput("contig", contig_f32),
            "non_contig": TensorOutput("non_contig", "master", "f32", (2, 3), non_contig_f32),
            "bf16": TensorInput("bf16", bf16_u2, dtype="bf16", shape=(4,)),
            "bytes_u8": TensorInput("bytes_u8", raw_bytes, dtype="u8", shape=(4,)),
            "ba_u8": TensorInput("ba_u8", raw_ba, dtype="u8", shape=(4,)),
            "mv_c": TensorInput("mv_c", mv_contig, dtype="i32", shape=(2, 3)),
            "mv_nc": TensorOutput("mv_nc", "buffer", "i32", (2, 3), np.asarray(mv_non_contig)),
            "scalar": TensorInput("scalar", scalar_f32),
            "empty2d": TensorInput("empty2d", empty_2d),
        },
    )
    inputs, _ = io_safetensors.read_safetensors_raw(st_path)
    by_name = {t.name: t for t in inputs}
    assert by_name["contig"].data == contig_f32.tobytes(order="C")
    assert by_name["non_contig"].data == non_contig_f32.tobytes(order="C")
    assert by_name["bf16"].data == bf16_u2.tobytes(order="C")
    assert by_name["bytes_u8"].data == raw_bytes
    assert by_name["ba_u8"].data == bytes(raw_ba)
    assert by_name["mv_c"].data == mv_contig.tobytes(order="C")
    assert by_name["mv_nc"].data == mv_non_contig.tobytes(order="C")
    assert by_name["scalar"].shape == () and by_name["scalar"].data == scalar_f32.tobytes(order="C")
    assert by_name["empty2d"].shape == (0, 4) and by_name["empty2d"].data == b""

    # 2. export_step_to_safetensors uses read_weights fast path for derived/master/buffer
    s = SeriesStore.create(tmp_path / "p6_export", segment_steps=4)
    w_t = torch.linspace(-1.0, 1.0, 32, dtype=torch.float32)
    d_t = w_t.to(torch.bfloat16)
    m_t = torch.zeros(32, dtype=torch.float32)
    v_t = torch.ones(32, dtype=torch.float32) * 1e-3
    adapters.ingest_torch_checkpoint(
        s,
        0,
        {("w", "master"): w_t, ("w", "derived"): d_t, ("w", "m"): m_t, ("w", "v"): v_t},
    )

    before = s.metrics().blocks_decoded
    exp_der = io_safetensors.export_step_to_safetensors(
        s, 0, tmp_path / "exp_der.safetensors", tensor_class="derived"
    )
    assert s.metrics().blocks_decoded - before == 2
    with safe_open(str(exp_der), framework="pt", device="cpu") as sf:
        assert list(sf.keys()) == ["w"]
        assert torch.equal(sf.get_tensor("w").view(torch.uint16), d_t.view(torch.uint16))

    exp_m = io_safetensors.export_step_to_safetensors(
        s, 0, tmp_path / "exp_m.safetensors", tensor_class="m"
    )
    with safe_open(str(exp_m), framework="pt", device="cpu") as sf:
        assert list(sf.keys()) == ["w"]
        assert torch.equal(sf.get_tensor("w"), m_t)

    # 3. adapters.to_torch_tensor normalizes big-endian bf16 and caches torch/dtype_map safely
    be_u16 = np.array([0x3F80, 0x8000, 0x7FC1], dtype=">u2")
    be_out = TensorOutput("be", "derived", "bf16", (3,), be_u16)
    t_be = adapters.to_torch_tensor(be_out)
    assert t_be.dtype == torch.bfloat16
    assert torch.equal(t_be.view(torch.uint16), torch.tensor([0x3F80, 0x8000, 0x7FC1], dtype=torch.uint16))
    for _ in range(3):
        ti = adapters.from_torch_tensor("rep", torch.arange(4, dtype=torch.float32))
        assert ti.dtype == "f32"


def test_p2_bytes_to_numpy_alignment_edge_shapes_and_torch_conversion(tmp_path: Path) -> None:
    store = SeriesStore.create(tmp_path / "p2_align", segment_steps=4)
    cases: list[tuple[str, np.ndarray, str, tuple[int, ...]]] = [
        ("s_f64", np.array(3.141592653589793, dtype="<f8"), "f64", ()),
        ("s_i64", np.array(-42, dtype="<i8"), "i64", ()),
        ("s_f32", np.array(1.25, dtype="<f4"), "f32", ()),
        ("s_bf16", np.array(0x3F80, dtype="<u2"), "bf16", ()),
        ("s_f16", np.array(1.5, dtype="<f2"), "f16", ()),
        ("s_u8", np.array(250, dtype=np.uint8), "u8", ()),
        ("s_bool", np.array(True, dtype=np.bool_), "bool", ()),
        ("o_f64", np.array([2.718281828459045], dtype="<f8"), "f64", (1,)),
        ("o_i64", np.array([99], dtype="<i8"), "i64", (1,)),
        ("o_f32", np.array([-0.5], dtype="<f4"), "f32", (1,)),
        ("o_bf16", np.array([0x7FC1], dtype="<u2"), "bf16", (1,)),
        ("o_f16", np.array([-2.25], dtype="<f2"), "f16", (1,)),
        ("o_u8", np.array([7], dtype=np.uint8), "u8", (1,)),
        ("o_bool", np.array([False], dtype=np.bool_), "bool", (1,)),
        ("e_f64", np.zeros((0, 4), dtype="<f8"), "f64", (0, 4)),
        ("e_i64", np.zeros((0, 4), dtype="<i8"), "i64", (0, 4)),
        ("e_f32", np.zeros((0, 4), dtype="<f4"), "f32", (0, 4)),
        ("e_bf16", np.zeros((0, 4), dtype="<u2"), "bf16", (0, 4)),
        ("e_f16", np.zeros((0, 4), dtype="<f2"), "f16", (0, 4)),
        ("e_u8", np.zeros((0, 4), dtype=np.uint8), "u8", (0, 4)),
        ("e_bool", np.zeros((0, 4), dtype=np.bool_), "bool", (0, 4)),
    ]

    inputs = [
        TensorInput(name, arr, tensor_class="buffer", dtype=dt, shape=shape)
        for name, arr, dt, shape in cases
    ]
    store.ingest_step(0, inputs)
    step0 = store.read_step(0)

    for name, expected_arr, dt, shape in cases:
        out = step0.get(name, tensor_class="buffer")
        assert out.shape == shape
        assert out.array.shape == shape
        assert out.array.flags.aligned is True
        assert out.array.flags.c_contiguous is True
        assert out.array.flags.writeable is True
        assert out.raw_bytes() == expected_arr.tobytes(order="C")

        if expected_arr.size > 0:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                t = out.to_torch()
            assert caught == [], f"unexpected warnings on to_torch() for {name}: {caught}"
            if dt == "bf16":
                assert t.dtype == torch.bfloat16
                assert torch.equal(t.view(torch.uint16), torch.from_numpy(expected_arr.copy()))
            else:
                assert torch.equal(t, torch.from_numpy(expected_arr.copy()))


def test_p6_ingest_safetensors_file_streaming_fd_clean_and_truncation_safe(tmp_path: Path) -> None:
    st_path = tmp_path / "model.safetensors"
    raw_u16 = torch.tensor(
        [0x0000, 0x8000, 0x0001, 0x7F7F, 0x7F80, 0xFF80, 0x7FC1, 0xFFFF],
        dtype=torch.uint16,
    )
    bf16_t = raw_u16.view(torch.bfloat16).reshape(2, 4)
    f32_t = torch.linspace(-2.0, 2.0, 1024, dtype=torch.float32).reshape(32, 32)
    m_t = torch.arange(1024, dtype=torch.float32).reshape(32, 32) * 0.01

    save_file(
        {"weight": f32_t, "derived_w": bf16_t, "opt.exp_avg": m_t},
        str(st_path),
        metadata={"epoch": "3", "format": "pt"},
    )

    def resolver(name: str) -> str:
        if name == "derived_w":
            return "derived"
        if name == "opt.exp_avg":
            return "m"
        return "master"

    store = SeriesStore.create(
        tmp_path / "st_stream_store",
        segment_steps=16,
        direct_segment_threshold_bytes=1,
        view=ViewConfig(enabled=True, block_elems=256, dtypes=("f32",)),
    )
    written = io_safetensors.ingest_safetensors_file(
        store,
        0,
        st_path,
        class_resolver=resolver,
        small_records={"extra": b"ok"},
    )
    assert written > 0

    # Verify repeated ingest_safetensors_file calls to WAL do not retain any extra FDs on st_path
    wal_store = SeriesStore.create(
        tmp_path / "st_stream_wal_fd",
        segment_steps=16,
        direct_segment_threshold_bytes=64 * 1024 * 1024,
    )
    fds_before = len(os.listdir("/dev/fd")) if Path("/dev/fd").exists() else None
    for sid in range(3):
        io_safetensors.ingest_safetensors_file(wal_store, sid, st_path, class_resolver=resolver)
    if fds_before is not None:
        fds_after = len(os.listdir("/dev/fd"))
        assert fds_after <= fds_before
    wal_store.close()

    step0 = store.read_step(0)
    assert step0.get("weight", "master").raw_bytes() == f32_t.numpy().tobytes()
    assert step0.get("derived_w", "derived").raw_bytes() == raw_u16.numpy().tobytes()
    assert step0.get("opt.exp_avg", "m").raw_bytes() == m_t.numpy().tobytes()
    assert step0.small_records["extra"] == b"ok"
    assert '"epoch": "3"' in step0.small_records["__safetensors_metadata__"].decode("utf-8")
    assert store.verify().n_steps == 1

    # Truncated safetensors file raises a clean ValueError/ChronosIoError without crashing
    trunc_path = tmp_path / "truncated.safetensors"
    full_bytes = st_path.read_bytes()
    trunc_path.write_bytes(full_bytes[:-16])
    with pytest.raises((ValueError, ChronosIoError)):
        io_safetensors.ingest_safetensors_file(store, 1, trunc_path, class_resolver=resolver)
    store.close()


def test_p6_pinned_buffer_pool_and_non_blocking_per_device_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Context manager, reuse, clear(), and LOCAL_WORLD_SIZE ResourceWarning
    with adapters.PinnedBufferPool(max_bytes=1024 * 1024, pin_memory=False) as pool:
        v0, h0 = pool.acquire((4, 8), torch.float32)
        assert v0.shape == (4, 8) and v0.dtype == torch.float32
        assert pool.misses == 1 and pool.hits == 0
        assert pool.allocated_bytes == 128 and pool.idle_bytes == 0
        pool.release(h0)
        assert pool.idle_bytes == 128
        v1, h1 = pool.acquire((4, 8), torch.float32)
        assert pool.hits == 1
        assert v1.data_ptr() == v0.data_ptr()
        pool.release(h1)
    assert pool.allocated_bytes == 0 and pool.idle_bytes == 0

    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    per_rank = chronosdb._core.available_ram_per_rank_bytes()
    assert per_rank is not None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_pool = adapters.PinnedBufferPool(max_bytes=(per_rank // 2) + 1024, pin_memory=False)
    assert any(
        issubclass(w.category, ResourceWarning)
        and "pinned_pool_oom_risk" in str(w.message)
        and "LOCAL_WORLD_SIZE=8" in str(w.message)
        for w in caught
    )
    warn_pool.clear()

    # 2. Mocked multi-device CUDA D2H verifies per-device torch.cuda.synchronize(dev)
    events: list[tuple[str, Any]] = []
    real_torch = torch

    class _CopyProxy:
        def __init__(self, inner: torch.Tensor) -> None:
            self._t = inner

        @property
        def dtype(self) -> Any:
            return self._t.dtype

        @property
        def shape(self) -> Any:
            return self._t.shape

        def view(self, dt: Any) -> _CopyProxy:
            return _CopyProxy(self._t.view(dt))

        def reshape(self, sh: Any) -> _CopyProxy:
            return _CopyProxy(self._t.reshape(sh))

        def element_size(self) -> int:
            return int(self._t.element_size())

        def numpy(self) -> np.ndarray[Any, Any]:
            return self._t.numpy()

        def copy_(self, src: Any, non_blocking: bool = False) -> _CopyProxy:
            events.append(("copy_", (src.device, non_blocking)))
            self._t.copy_(src._cpu)
            return self

    class _FakeCudaTensor:
        def __init__(self, cpu_tensor: torch.Tensor, dev: str) -> None:
            self._cpu = cpu_tensor
            self.device = dev
            self.is_cuda = True
            self.dtype = cpu_tensor.dtype
            self.shape = cpu_tensor.shape

        def detach(self) -> _FakeCudaTensor:
            return self

        def contiguous(self) -> _FakeCudaTensor:
            return self

    def fake_empty(shape: Any, *, dtype: Any, device: str = "cpu", pin_memory: bool = False) -> Any:
        return _CopyProxy(real_torch.empty(shape, dtype=dtype, device=device, pin_memory=pin_memory))

    def fake_sync(dev: Any = None) -> None:
        if dev is None:
            raise AssertionError("global torch.cuda.synchronize() must not be called; expected per-device sync")
        events.append(("sync", dev))

    fake_cuda = SimpleNamespace(is_available=lambda: False, synchronize=fake_sync)
    mock_torch = SimpleNamespace(
        float32=real_torch.float32,
        bfloat16=real_torch.bfloat16,
        float16=real_torch.float16,
        float64=real_torch.float64,
        int8=real_torch.int8,
        uint8=real_torch.uint8,
        int16=real_torch.int16,
        uint16=real_torch.uint16,
        int32=real_torch.int32,
        int64=real_torch.int64,
        bool=real_torch.bool,
        empty=fake_empty,
        from_numpy=real_torch.from_numpy,
        cuda=fake_cuda,
    )
    monkeypatch.setattr(adapters, "_TORCH_MODULE", mock_torch)
    monkeypatch.setattr(adapters, "_TORCH_DTYPE_MAP", None)

    store = SeriesStore.create(tmp_path / "p6_cuda_mock", segment_steps=4)

    class _RecordingStore:
        def __init__(self, inner: SeriesStore) -> None:
            self._inner = inner

        def ingest_step(self, step_id: int, tensors: Any, small_records: Any = None) -> int:
            events.append(("ingest_step", step_id))
            return self._inner.ingest_step(step_id, tensors, small_records=small_records)

        def ingest_step_async(self, step_id: int, tensors: Any, small_records: Any = None) -> None:
            events.append(("ingest_step_async", step_id))
            self._inner.ingest_step_async(step_id, tensors, small_records=small_records)

    rec_store = _RecordingStore(store)

    t0 = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32).reshape(4, 4)
    t1 = torch.tensor([0x3F80, 0x8000, 0x7FC1, 0xFF80], dtype=torch.uint16).view(torch.bfloat16)
    t2 = torch.arange(8, dtype=torch.float32)

    with adapters.PinnedBufferPool(max_bytes=1024 * 1024, pin_memory=False) as d2h_pool:
        adapters.ingest_torch_checkpoint(
            rec_store,
            0,
            {
                ("w0", "master"): _FakeCudaTensor(t0, "cuda:0"),
                ("w1", "derived"): _FakeCudaTensor(t1, "cuda:1"),
                ("cpu_w", "buffer"): t2,
            },
            non_blocking=True,
            pinned_pool=d2h_pool,
        )
        # Borrowed buffers must be released right after ingest returns
        assert d2h_pool.idle_bytes == d2h_pool.allocated_bytes and d2h_pool.allocated_bytes > 0
        sync_idx_0 = events.index(("sync", "cuda:0"))
        sync_idx_1 = events.index(("sync", "cuda:1"))
        ingest_idx = events.index(("ingest_step", 0))
        assert sync_idx_0 < ingest_idx and sync_idx_1 < ingest_idx
        assert [ev for ev in events if ev[0] == "sync"] == [("sync", "cuda:0"), ("sync", "cuda:1")]
        assert ("copy_", ("cuda:0", True)) in events
        assert ("copy_", ("cuda:1", True)) in events

        events.clear()
        adapters.ingest_torch_checkpoint_async(
            rec_store,
            1,
            {
                ("w0", "master"): _FakeCudaTensor(t0 + 1.0, "cuda:0"),
                ("w1", "derived"): _FakeCudaTensor(t1, "cuda:1"),
                ("cpu_w", "buffer"): t2,
            },
            non_blocking=True,
            pinned_pool=d2h_pool,
        )
        assert d2h_pool.hits >= 2
        assert d2h_pool.idle_bytes == d2h_pool.allocated_bytes
        sync_idx_0 = events.index(("sync", "cuda:0"))
        sync_idx_1 = events.index(("sync", "cuda:1"))
        ingest_async_idx = events.index(("ingest_step_async", 1))
        assert sync_idx_0 < ingest_async_idx and sync_idx_1 < ingest_async_idx

    store.wait_async()
    out0, _ = adapters.read_torch_checkpoint(store, 0)
    assert torch.equal(out0["w0"], t0)
    assert torch.equal(out0["w1"].view(torch.uint16), t1.view(torch.uint16))
    assert torch.equal(out0["cpu_w"], t2)
    out1, _ = adapters.read_torch_checkpoint(store, 1)
    assert torch.equal(out1["w0"], t0 + 1.0)
    assert store.verify().n_steps == 2
    store.close()
