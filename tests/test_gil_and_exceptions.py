"""Concurrency (GIL release), exception mapping (`PB-v2-04`), and baseline helper tests."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from chronosdb import (
    ChronosCorruptionError,
    ChronosError,
    ChronosFormatError,
    ChronosIoError,
    ChronosStateError,
    SeriesStore,
    TensorInput,
    ViewConfig,
    zipnn_compress_tensor,
    zipnn_decompress_tensor,
    zstd_compress,
    zstd_decompress,
)


def test_gil_released_during_heavy_ingest_and_flush(tmp_path: Path) -> None:
    series_dir = tmp_path / "gil_release"
    store = SeriesStore.create(series_dir, segment_steps=8, exact_zstd_level=16)
    rng = np.random.default_rng(7)
    # Pre-allocate all NumPy arrays BEFORE starting the heartbeat thread so no NumPy C calls
    # or Python loop overhead can release the GIL inside the measured Rust calls.
    heavy_arr = rng.standard_normal(2 * 1024 * 1024, dtype=np.float32)  # 8 MiB incompressible noise
    flush_steps = [
        (step, rng.standard_normal(256 * 1024, dtype=np.float32))
        for step in range(1, 5)
    ]

    ticks = 0
    stop_flag = threading.Event()

    def heartbeat() -> None:
        nonlocal ticks
        while not stop_flag.is_set():
            ticks += 1
            time.sleep(0.002)

    t = threading.Thread(target=heartbeat, daemon=True)
    t.start()
    try:
        # 1. Single isolated Rust ingest_step call (no Python loop or NumPy RNG inside window)
        ticks_before_ingest = ticks
        store.ingest_step(0, [TensorInput("big_w", heavy_arr)])
        ingest_ticks = ticks - ticks_before_ingest

        for step, arr in flush_steps:
            store.ingest_step(step, [TensorInput("big_w", arr)])

        # 2. Single isolated Rust flush() call (builds segment + index + fsync)
        ticks_before_flush = ticks
        meta = store.flush()
        flush_ticks = ticks - ticks_before_flush
    finally:
        stop_flag.set()
        t.join(timeout=5.0)

    assert meta is not None and meta["segment_id"] == 0
    assert store.segment_ids == [0]
    assert ingest_ticks >= 2, (
        f"expected heartbeat thread to run while Rust ingest_step released GIL, got ingest_ticks={ingest_ticks}"
    )
    assert flush_ticks >= 1, (
        f"expected heartbeat thread to run while Rust flush released GIL, got flush_ticks={flush_ticks}"
    )


def test_typed_exception_hierarchy_and_bit_rot(tmp_path: Path) -> None:
    assert issubclass(ChronosCorruptionError, ChronosError)
    assert issubclass(ChronosFormatError, ChronosError)
    assert issubclass(ChronosStateError, ChronosError)
    assert issubclass(ChronosIoError, ChronosError)

    # 1. Missing directory -> ChronosIoError
    with pytest.raises(ChronosIoError, match="I/O error"):
        SeriesStore.open(tmp_path / "does_not_exist")

    # 2. Invalid magic in manifest.bin -> ChronosFormatError
    bad_dir = tmp_path / "bad_manifest_dir"
    bad_dir.mkdir()
    (bad_dir / "manifest.bin").write_bytes(b"NOPE" + b"\x00" * 64)
    with pytest.raises(ChronosFormatError, match="invalid magic bytes"):
        SeriesStore.open(bad_dir)

    # 3. Buffer validation errors (byte length, non-C-contiguous, big-endian)
    series_dir = tmp_path / "errors_series"
    store = SeriesStore.create(series_dir, segment_steps=4)

    non_contig = np.arange(12, dtype="<f4").reshape(3, 4).T
    with pytest.raises(ValueError, match="C-contiguous"):
        TensorInput("bad_stride", non_contig)

    big_endian = np.array([1.0, 2.0], dtype=">f4")
    with pytest.raises(ValueError, match="big-endian"):
        TensorInput("bad_endian", big_endian)

    with pytest.raises(ValueError, match="expected 16 bytes"):
        store.ingest_step(0, [TensorInput("bad_len", b"\x00" * 8, dtype="f32", shape=(4,))])

    # 4. Duplicate step_id -> ChronosStateError
    store.ingest_step(0, [TensorInput("w", np.arange(64, dtype="<f4"))])
    with pytest.raises(ChronosStateError, match="already exists"):
        store.ingest_step(0, [TensorInput("w", np.arange(64, dtype="<f4"))])
    store.flush()
    del store

    # 5. Bit-rot in s000000.seg -> ChronosCorruptionError
    seg_path = series_dir / "s000000.seg"
    raw = bytearray(seg_path.read_bytes())
    raw[-10] ^= 0x01  # inside CKSG footer
    seg_path.write_bytes(raw)
    with pytest.raises(ChronosCorruptionError, match="CRC32C mismatch in SegmentFooter"):
        SeriesStore.open(series_dir)

    # 6. Mismatched explicit dtype overrides -> ValueError
    with pytest.raises(ValueError, match="incompatible"):
        TensorInput("bad_override", np.array([1, 2], dtype="<i4"), dtype="f32")

    # 7. Missing step on read_step -> ChronosStateError
    s_ok = SeriesStore.create(tmp_path / "missing_step", segment_steps=4)
    with pytest.raises(ChronosStateError, match="step 999 not found"):
        s_ok.read_step(999)


def test_native_zstd_and_zipnn_helpers_roundtrip_and_negative() -> None:
    import struct

    for dt_str, np_dt in (("f32", "<f4"), ("f16", "<f2"), ("i32", "<i4")):
        arr = np.arange(512, dtype=np_dt)
        raw = arr.tobytes()

        zcomp = zstd_compress(arr, level=3)
        assert zstd_decompress(zcomp) == raw

        zncomp = zipnn_compress_tensor(arr, dt_str, level=3)
        assert zipnn_decompress_tensor(zncomp, dt_str) == raw

    bf16_raw = np.array([0x0000, 0x8000, 0x7FC1, 0xFFFF] * 64, dtype="<u2")
    zn_bf16 = zipnn_compress_tensor(bf16_raw, "bf16", level=3)
    assert zipnn_decompress_tensor(zn_bf16, "bf16") == bf16_raw.tobytes()

    with pytest.raises(ChronosCorruptionError, match="truncated input buffer"):
        zstd_decompress(b"")
    with pytest.raises(ChronosFormatError, match="codec error"):
        zstd_decompress(b"not a valid zstd stream")
    big_comp = zstd_compress(b"\x00" * 4096, level=3)
    with pytest.raises(ChronosCorruptionError, match="exceeded cap 128 bytes"):
        zstd_decompress(big_comp, max_raw_bytes=128)

    with pytest.raises(ChronosCorruptionError, match="truncated input buffer"):
        zipnn_decompress_tensor(zn_bf16[:5], "bf16")
    with pytest.raises(ChronosCorruptionError, match="zipnn plane count 7 != expected 2"):
        zipnn_decompress_tensor(b"\x07" + zn_bf16[1:], "bf16")
    oversize_hdr = bytes([2]) + struct.pack("<II", 600 * 1024 * 1024, 4) + b"\x00\x00\x00\x00"
    with pytest.raises(ChronosCorruptionError, match="exceeds cap"):
        zipnn_decompress_tensor(oversize_hdr, "bf16")
    zero_comp_hdr = bytes([2]) + struct.pack("<II", 4, 0)
    with pytest.raises(ChronosCorruptionError, match="truncated input buffer"):
        zipnn_decompress_tensor(zero_comp_hdr, "bf16")
    c_p0 = zstd_compress(b"\x00\x01\x02\x03", level=3)
    c_p1 = zstd_compress(b"\x04\x05", level=3)
    mismatched_planes = (
        bytes([2])
        + struct.pack("<II", 4, len(c_p0))
        + c_p0
        + struct.pack("<II", 2, len(c_p1))
        + c_p1
    )
    with pytest.raises(ChronosCorruptionError, match="zipnn mismatched plane byte lengths"):
        zipnn_decompress_tensor(mismatched_planes, "bf16")
    with pytest.raises(ChronosCorruptionError, match="trailing unparsed bytes"):
        zipnn_decompress_tensor(zn_bf16 + b"\x99", "bf16")


def test_pep3118_post_ingest_mutation_and_empty_2d_array(tmp_path: Path) -> None:
    store = SeriesStore.create(tmp_path / "pep3118_safe", segment_steps=4)
    arr = np.arange(256 * 1024, dtype="<f4")
    expected = arr.tobytes()
    empty_2d = np.zeros((0, 64), dtype="<f4")
    mv = memoryview(np.arange(16, dtype="<i4"))

    store.ingest_step(
        0,
        [
            TensorInput("w", arr),
            TensorInput("empty2d", empty_2d, tensor_class="buffer"),
            TensorInput("mv_i32", mv, tensor_class="buffer", dtype="i32", shape=(16,)),
        ],
    )
    # Synchronous ingest_step copies/snapshots PEP-3118 buffers before returning
    arr[:] = 0.0
    rep = store.verify()
    assert rep.n_steps == 1
    got = store.read_step(0)
    assert got.get("w").raw_bytes() == expected
    assert got.get("empty2d", "buffer").shape == (0, 64)
    assert got.get("empty2d", "buffer").raw_bytes() == b""
    assert got.get("mv_i32", "buffer").raw_bytes() == np.arange(16, dtype="<i4").tobytes()


def test_concurrent_reader_during_multi_batch_ingest(tmp_path: Path) -> None:
    # 4 x 26 MiB = 104 MiB (> 96 MiB INGEST_BATCH_TARGET_BYTES -> spans multiple GIL/Rayon batches)
    series_dir = tmp_path / "multi_batch_concurrent"
    store = SeriesStore.create(series_dir, segment_steps=4)
    seed_arr = np.arange(1024, dtype="<f4")
    seed_bytes = seed_arr.tobytes()
    store.ingest_step(0, [TensorInput(f"w{i}", seed_arr + i) for i in range(4)])
    store.flush()

    chunks = [
        (np.arange(6_500_000, dtype="<f4") * 1e-6 + float(i + 1))
        for i in range(4)
    ]
    expected_bytes = [c.tobytes() for c in chunks]

    reader_iters = 0
    reader_errors: list[BaseException] = []
    stop = threading.Event()
    started = threading.Event()

    def concurrent_reader() -> None:
        nonlocal reader_iters
        started.set()
        try:
            while not stop.is_set():
                s0 = store.read_step(0)
                for idx in range(4):
                    expected_step0 = (seed_arr + idx).tobytes()
                    assert len(s0.get(f"w{idx}").raw_bytes()) == len(seed_bytes)
                    assert s0.get(f"w{idx}").raw_bytes() == expected_step0
                reader_iters += 1
        except BaseException as exc:  # pragma: no cover - surfaced below
            reader_errors.append(exc)

    t = threading.Thread(target=concurrent_reader, daemon=True)
    t.start()
    started.wait(timeout=5.0)
    try:
        store.ingest_step(
            1,
            [TensorInput(f"w{i}", chunks[i]) for i in range(4)],
        )
        # Safe to overwrite submitted buffers immediately once synchronous ingest_step returns
        for arr in chunks:
            arr[:] = -1.0
    finally:
        stop.set()
        t.join(timeout=5.0)

    assert not reader_errors, f"concurrent reader failed: {reader_errors!r}"
    assert reader_iters >= 1, "expected concurrent reader to complete at least 1 read cycle during ingest"
    assert store.verify().n_steps == 2
    got = store.read_step(1)
    for i in range(4):
        assert got.get(f"w{i}").raw_bytes() == expected_bytes[i]


def test_async_ingest_parallel_striped_copy_and_buffer_release(tmp_path: Path) -> None:
    store = SeriesStore.create(tmp_path / "async_striped", segment_steps=4)
    rng = np.random.default_rng(99)

    f32_arrays = [
        np.ascontiguousarray(rng.standard_normal(1_500_000, dtype=np.float32))  # ~6 MiB each
        for _ in range(4)
    ]
    bf16_arr = np.ascontiguousarray(rng.integers(0, 65536, size=3_000_000, dtype="<u2"))  # ~6 MiB
    ba = bytearray(rng.integers(0, 256, size=6 * 1024 * 1024, dtype=np.uint8).tobytes())
    raw_bytes = rng.integers(0, 256, size=6 * 1024 * 1024, dtype=np.uint8).tobytes()
    mv_backing = np.ascontiguousarray(rng.integers(0, 256, size=4 * 1024 * 1024, dtype=np.uint8))
    mv = memoryview(mv_backing)
    empty_2d = np.zeros((0, 64), dtype="<f4")

    expected = {f"w{i}": arr.tobytes() for i, arr in enumerate(f32_arrays)}
    expected["bf16_w"] = bf16_arr.tobytes()
    expected["ba_buf"] = bytes(ba)
    expected["bytes_buf"] = raw_bytes
    expected["mv_buf"] = mv_backing.tobytes()

    inputs = [
        *[TensorInput(f"w{i}", arr) for i, arr in enumerate(f32_arrays)],
        TensorInput("bf16_w", bf16_arr, dtype="bf16", shape=(3_000_000,)),
        TensorInput("ba_buf", ba, tensor_class="buffer", dtype="u8", shape=(len(ba),)),
        TensorInput("bytes_buf", raw_bytes, tensor_class="buffer", dtype="u8", shape=(len(raw_bytes),)),
        TensorInput("mv_buf", mv, tensor_class="buffer", dtype="u8", shape=(len(mv),)),
        TensorInput("empty2d", empty_2d, tensor_class="buffer"),
    ]

    store.ingest_step_async(0, inputs)

    # All Py_buffers must be released before ingest_step_async returns:
    # 1. Resizing bytearray raises BufferError if ob_exports > 0.
    ba.append(0)
    # 2. Mutating source buffers in-place immediately must not affect the captured snapshot.
    for arr in f32_arrays:
        arr[:] = 0.0
    bf16_arr[:] = 0
    ba[:-1] = b"\x00" * (len(ba) - 1)
    mv_backing[:] = 0

    store.wait_async()
    rep = store.verify()
    assert rep.n_steps == 1
    got = store.read_step(0)
    for i in range(4):
        assert got.get(f"w{i}").raw_bytes() == expected[f"w{i}"]
    assert got.get("bf16_w").raw_bytes() == expected["bf16_w"]
    assert got.get("ba_buf", "buffer").raw_bytes() == expected["ba_buf"]
    assert got.get("bytes_buf", "buffer").raw_bytes() == expected["bytes_buf"]
    assert got.get("mv_buf", "buffer").raw_bytes() == expected["mv_buf"]
    assert got.get("empty2d", "buffer").shape == (0, 64)
    assert got.get("empty2d", "buffer").raw_bytes() == b""


def test_async_ingest_mid_batch_validation_error_releases_buffers(tmp_path: Path) -> None:
    store = SeriesStore.create(tmp_path / "async_err_release", segment_steps=4)
    ba = bytearray(b"\x11" * 4096)
    bad_non_contig = np.arange(12, dtype="<f4").reshape(3, 4).T

    with pytest.raises(ValueError, match="expected 16 bytes"):
        store.ingest_step_async(
            0,
            [
                TensorInput("ok_ba", ba, tensor_class="buffer", dtype="u8", shape=(len(ba),)),
                TensorInput("bad_len", b"\x00" * 8, dtype="f32", shape=(4,)),
            ],
        )
    ba.append(0x22)  # BufferError if Py_buffer on tensor 0 leaked

    with pytest.raises(ValueError, match="C-contiguous"):
        store._core.ingest_step_async(
            0,
            [
                ("ok_ba", "buffer", "u8", [len(ba)], ba),
                ("bad_stride", "master", "f32", [4, 3], bad_non_contig),
            ],
            None,
        )
    ba.append(0x33)


def test_c1_multi_batch_prevalidation_leaves_manifest_and_wal_untouched(tmp_path: Path) -> None:
    from chronosdb import ViewConfig

    series_dir = tmp_path / "c1_prevalidation"
    store = SeriesStore.create(
        series_dir,
        segment_steps=8,
        direct_segment_threshold_bytes=512 * 1024 * 1024,
        view=ViewConfig(enabled=False),
    )
    seed = np.arange(64, dtype="<f4")
    store.ingest_step(0, [TensorInput("seed", seed)])

    manifest_before = (series_dir / "manifest.bin").read_bytes()
    schema_before = list(store.schema)
    wal_len_before = (series_dir / "wal.log").stat().st_size

    # > 96 MiB across batch 1 (2 x 52 MiB) + invalid tensor in batch 2
    big_a = np.zeros(13 * 1024 * 1024, dtype="<f4")
    big_b = np.zeros(13 * 1024 * 1024, dtype="<f4")
    bad_len = np.zeros(4, dtype="<f4")
    with pytest.raises(ValueError, match="expected 32 bytes"):
        store._core.ingest_step(
            1,
            [
                ("big_a", "master", "f32", [len(big_a)], big_a),
                ("big_b", "master", "f32", [len(big_b)], big_b),
                ("new_bad_len", "master", "f32", [8], bad_len),
            ],
            None,
        )

    assert (series_dir / "manifest.bin").read_bytes() == manifest_before
    assert store.schema == schema_before
    assert (series_dir / "wal.log").stat().st_size == wal_len_before
    assert store.step_ids == [0]

    non_contig = np.arange(12, dtype="<f4").reshape(3, 4).T
    with pytest.raises(ValueError, match="C-contiguous"):
        store._core.ingest_step(
            1,
            [
                ("big_a", "master", "f32", [len(big_a)], big_a),
                ("big_b", "master", "f32", [len(big_b)], big_b),
                ("new_bad_stride", "master", "f32", [4, 3], non_contig),
            ],
            None,
        )

    assert (series_dir / "manifest.bin").read_bytes() == manifest_before
    assert store.schema == schema_before
    assert (series_dir / "wal.log").stat().st_size == wal_len_before
    assert store.step_ids == [0]

    step1 = np.arange(64, dtype="<f4") + 10.0
    store.ingest_step(1, [TensorInput("seed", step1)])
    assert store.read_step(0).get("seed").raw_bytes() == seed.tobytes()
    assert store.read_step(1).get("seed").raw_bytes() == step1.tobytes()
    assert store.verify().n_steps == 2


def test_c5_pep3118_rejects_object_dtype_and_accepts_primitive_formats(tmp_path: Path) -> None:
    obj_arr = np.array(["a", "b"], dtype=object)
    with pytest.raises(ValueError, match="object-dtype PEP-3118"):
        zstd_compress(obj_arr)
    with pytest.raises(ValueError, match="object-dtype PEP-3118"):
        zstd_compress(memoryview(obj_arr))

    store = SeriesStore.create(tmp_path / "c5_obj")
    with pytest.raises(ValueError, match="object-dtype PEP-3118"):
        store._core.ingest_step(0, [("obj", "buffer", "u64", [2], obj_arr)], None)
    with pytest.raises(ValueError, match="object-dtype PEP-3118"):
        store._core.ingest_step_async(0, [("obj", "buffer", "u64", [2], obj_arr)], None)

    for dt in (np.uint8, np.int8, np.bool_, np.float16, np.float32, np.float64, np.uint16, np.int32, np.int64):
        arr = np.array([1, 0, 1, 0], dtype=dt)
        assert zstd_decompress(zstd_compress(arr)) == arr.tobytes()


def test_c2_close_context_manager_async_errors_and_gil_release(tmp_path: Path) -> None:
    cm_dir = tmp_path / "c2_cm"
    w = np.arange(16, dtype="<f4")
    with SeriesStore.create(cm_dir, segment_steps=4) as store:
        assert store.closed is False
        store.ingest_step_async(0, [TensorInput("w", w)])

    assert store.closed is True
    assert store.path == cm_dir
    store.close()  # idempotent
    assert store.closed is True

    for call in (
        lambda: store.step_ids,
        lambda: store.ingest_step(1, [TensorInput("w", w)]),
        lambda: store.read_step(0),
        lambda: store.flush(),
        lambda: store.verify(),
        lambda: store.metrics(),
        lambda: store.read_weights([0]),
    ):
        with pytest.raises(ChronosStateError, match="closed"):
            call()

    with SeriesStore.open(cm_dir) as reopened:
        assert reopened.step_ids == [0]
        assert reopened.read_step(0).get("w").raw_bytes() == w.tobytes()

    # Exception inside `with` is not suppressed and store is closed
    exc_dir = tmp_path / "c2_exc"
    s_exc = SeriesStore.create(exc_dir, segment_steps=4)
    with pytest.raises(RuntimeError, match="boom"):
        with s_exc:
            raise RuntimeError("boom")
    assert s_exc.closed is True

    # Pending async error is propagated on close() / __exit__() and store ends closed
    err_dir = tmp_path / "c2_async_err"
    s_err = SeriesStore.create(err_dir, segment_steps=4)
    s_err.ingest_step(0, [TensorInput("w", w)])
    s_err.ingest_step_async(0, [TensorInput("w", w + 1.0)])
    with pytest.raises(ChronosStateError, match="already exists"):
        s_err.__exit__(None, None, None)
    assert s_err.closed is True
    s_err.close()

    # close() releases the GIL while waiting for in-flight ingest_step_async
    gil_dir = tmp_path / "c2_gil"
    s_gil = SeriesStore.create(gil_dir, segment_steps=8, exact_zstd_level=16)
    heavy = np.random.default_rng(13).standard_normal(2 * 1024 * 1024, dtype=np.float32)
    ticks = 0
    stop_flag = threading.Event()

    def heartbeat() -> None:
        nonlocal ticks
        while not stop_flag.is_set():
            ticks += 1
            time.sleep(0.002)

    t = threading.Thread(target=heartbeat, daemon=True)
    t.start()
    try:
        s_gil.ingest_step_async(0, [TensorInput("heavy", heavy)])
        ticks_before = ticks
        s_gil.close()
        close_ticks = ticks - ticks_before
    finally:
        stop_flag.set()
        t.join(timeout=5.0)

    assert s_gil.closed is True
    assert close_ticks >= 2, f"expected close() to release GIL, got close_ticks={close_ticks}"


def test_c4_concurrent_ingest_step_async_and_pybytes_zero_copy(tmp_path: Path) -> None:
    store = SeriesStore.create(
        tmp_path / "c4_concurrent",
        segment_steps=8,
        direct_segment_threshold_bytes=64 * 1024,
        view=ViewConfig(enabled=False),
    )
    rng = np.random.default_rng(2026)
    n_elems = 32 * 1024  # 128 KiB per f32 tensor (> direct_segment_threshold_bytes)
    step_arrays = [
        np.ascontiguousarray(rng.normal(0.0, 0.05, size=n_elems).astype("<f4"))
        for _ in range(4)
    ]
    step_bytes = [arr.tobytes() for arr in step_arrays]

    # 4 threads concurrently invoking ingest_step_async (2 ndarray, 2 immutable PyBytes)
    barrier = threading.Barrier(4)
    errors: list[BaseException] = []

    def submit(step_id: int) -> None:
        try:
            payload: object = step_bytes[step_id] if step_id % 2 == 0 else step_arrays[step_id]
            ti = TensorInput("w", payload, tensor_class="master", dtype="f32", shape=(n_elems,))
            barrier.wait(timeout=5.0)
            store.ingest_step_async(step_id, [ti])
        except BaseException as exc:  # pragma: no cover - captured for assertion
            errors.append(exc)

    threads = [threading.Thread(target=submit, args=(sid,)) for sid in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=15.0)
        assert not th.is_alive()

    assert errors == [], f"concurrent ingest_step_async errors: {errors}"
    store.wait_async()

    # Also verify PyBytes zero-copy on synchronous ingest_step (WAL path)
    wal_store = SeriesStore.create(
        tmp_path / "c4_pybytes_wal",
        segment_steps=8,
        direct_segment_threshold_bytes=64 * 1024 * 1024,
        view=ViewConfig(enabled=True, dtypes=("f32",)),
    )
    wal_store.ingest_step(
        0,
        [TensorInput("w", step_bytes[0], tensor_class="master", dtype="f32", shape=(n_elems,))],
    )
    wal_store.ingest_step_async(
        1,
        [TensorInput("w", step_bytes[1], tensor_class="master", dtype="f32", shape=(n_elems,))],
    )
    wal_store.wait_async()

    for sid in range(4):
        got = store.read_step(sid).get("w").raw_bytes()
        assert got == step_bytes[sid]
    assert store.verify().n_steps == 4

    assert wal_store.read_step(0).get("w").raw_bytes() == step_bytes[0]
    assert wal_store.read_step(1).get("w").raw_bytes() == step_bytes[1]
    assert wal_store.verify().n_steps == 2

    store.close()
    wal_store.close()
