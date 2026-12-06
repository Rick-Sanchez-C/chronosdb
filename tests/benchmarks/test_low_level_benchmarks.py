"""Low-level pytest-benchmark baselines targeting FFI boundary copies, serialization, and v2.2 primitives."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from chronosdb import (
    SeriesStore,
    TensorInput,
    TensorOutput,
    ViewConfig,
    adapters,
    io_safetensors,
    zipnn_compress_tensor,
    zipnn_decompress_tensor,
    zstd_compress,
    zstd_decompress,
)

pytestmark = pytest.mark.benchmark

_FOUR_MIB_F32_ELEMS = 1024 * 1024  # 4 MiB
_TWO_MIB_F32_ELEMS = 512 * 1024  # 2 MiB
_DEFAULT_BENCH_ROUNDS = 30


@pytest.fixture(scope="module")
def preallocated_buffers() -> dict[str, Any]:
    rng = np.random.default_rng(2026)
    arr_f32_4m = np.ascontiguousarray(rng.normal(0.0, 0.05, size=_FOUR_MIB_F32_ELEMS).astype("<f4"))
    arr_bf16_u16_4m = np.ascontiguousarray(
        torch.from_numpy(arr_f32_4m).to(torch.bfloat16).view(torch.uint16).numpy()
    )
    arr_f32_2m = np.ascontiguousarray(arr_f32_4m[:_TWO_MIB_F32_ELEMS])
    arr_f32_2m_next = np.ascontiguousarray(arr_f32_2m + np.float32(1e-3))
    arr_bf16_2m = np.ascontiguousarray(
        torch.from_numpy(arr_f32_2m).to(torch.bfloat16).view(torch.uint16).numpy()
    )

    small_256 = [
        TensorInput(f"layer.{i}.weight", np.ascontiguousarray(rng.normal(0.0, 0.05, size=1024).astype("<f4")))
        for i in range(256)
    ]

    t_f32_contig = torch.from_numpy(arr_f32_4m.reshape(1024, 1024).copy())
    t_f32_noncontig = t_f32_contig.t()
    t_bf16_contig = t_f32_contig.to(torch.bfloat16)
    t_bf16_noncontig = t_bf16_contig.t()

    ro_f32 = arr_f32_4m.copy()
    ro_f32.flags.writeable = False

    return {
        "arr_f32_4m": arr_f32_4m,
        "mv_f32_4m": memoryview(arr_f32_4m),
        "bytes_f32_4m": arr_f32_4m.tobytes(),
        "arr_bf16_u16_4m": arr_bf16_u16_4m,
        "arr_f32_2m": arr_f32_2m,
        "arr_f32_2m_next": arr_f32_2m_next,
        "arr_bf16_2m": arr_bf16_2m,
        "small_256": small_256,
        "zcomp_4m": zstd_compress(arr_f32_4m, level=3),
        "zn_f32_4m": zipnn_compress_tensor(arr_f32_4m, "f32", level=3),
        "zn_bf16_2m": zipnn_compress_tensor(arr_bf16_u16_4m, "bf16", level=3),
        "t_f32_contig": t_f32_contig,
        "t_f32_noncontig": t_f32_noncontig,
        "t_bf16_contig": t_bf16_contig,
        "t_bf16_noncontig": t_bf16_noncontig,
        "out_f32_w": TensorOutput("w", "master", "f32", (_FOUR_MIB_F32_ELEMS,), arr_f32_4m),
        "out_f32_ro": TensorOutput("w", "master", "f32", (_FOUR_MIB_F32_ELEMS,), ro_f32),
        "out_bf16_w": TensorOutput("w", "master", "bf16", (_FOUR_MIB_F32_ELEMS,), arr_bf16_u16_4m),
    }


@pytest.mark.parametrize("kind", ["ndarray_f32", "ndarray_bf16_u16", "memoryview", "bytes"])
def test_bench_ffi_ingest_buffer_types(
    benchmark, tmp_path: Path, preallocated_buffers: dict[str, Any], kind: str
) -> None:
    if kind == "ndarray_f32":
        ti = TensorInput("w", preallocated_buffers["arr_f32_4m"])
    elif kind == "ndarray_bf16_u16":
        ti = TensorInput(
            "w",
            preallocated_buffers["arr_bf16_u16_4m"],
            dtype="bf16",
            shape=(_FOUR_MIB_F32_ELEMS,),
        )
    elif kind == "memoryview":
        ti = TensorInput(
            "w",
            preallocated_buffers["mv_f32_4m"],
            dtype="f32",
            shape=(_FOUR_MIB_F32_ELEMS,),
        )
    else:
        ti = TensorInput(
            "w",
            preallocated_buffers["bytes_f32_4m"],
            dtype="f32",
            shape=(_FOUR_MIB_F32_ELEMS,),
        )

    counter = 0

    def setup():
        nonlocal counter
        if counter > 0:
            shutil.rmtree(tmp_path / f"ing_{kind}_{counter}", ignore_errors=True)
        counter += 1
        s = SeriesStore.create(
            tmp_path / f"ing_{kind}_{counter}",
            segment_steps=16,
            view=ViewConfig(enabled=False),
        )
        return (s,), {}

    benchmark.pedantic(lambda s: s.ingest_step(0, [ti]), setup=setup, rounds=_DEFAULT_BENCH_ROUNDS, warmup_rounds=1)


def test_bench_ffi_ingest_many_small_tensors(
    benchmark, tmp_path: Path, preallocated_buffers: dict[str, Any]
) -> None:
    small_256 = preallocated_buffers["small_256"]
    counter = 0

    def setup():
        nonlocal counter
        if counter > 0:
            shutil.rmtree(tmp_path / f"ing_small_{counter}", ignore_errors=True)
        counter += 1
        s = SeriesStore.create(
            tmp_path / f"ing_small_{counter}",
            segment_steps=16,
            view=ViewConfig(enabled=False),
        )
        return (s,), {}

    benchmark.pedantic(lambda s: s.ingest_step(0, small_256), setup=setup, rounds=_DEFAULT_BENCH_ROUNDS, warmup_rounds=1)


@pytest.mark.parametrize(
    "case",
    ["f32_contig", "f32_noncontig", "bf16_contig", "bf16_noncontig"],
)
def test_bench_adapters_from_torch_tensor(
    benchmark, preallocated_buffers: dict[str, Any], case: str
) -> None:
    tensor = preallocated_buffers[f"t_{case}"]
    benchmark(adapters.from_torch_tensor, "w", tensor)


@pytest.mark.parametrize("case", ["f32_w", "f32_ro", "bf16_w"])
def test_bench_adapters_to_torch_tensor(
    benchmark, preallocated_buffers: dict[str, Any], case: str
) -> None:
    out = preallocated_buffers[f"out_{case}"]
    benchmark(adapters.to_torch_tensor, out)


def test_bench_async_ingest_snapshot(
    benchmark, tmp_path: Path, preallocated_buffers: dict[str, Any]
) -> None:
    ti = TensorInput("w", preallocated_buffers["arr_f32_4m"])
    counter = 0

    def setup():
        nonlocal counter
        if counter > 0:
            shutil.rmtree(tmp_path / f"async_snap_{counter}", ignore_errors=True)
        counter += 1
        s = SeriesStore.create(
            tmp_path / f"async_snap_{counter}",
            segment_steps=16,
            view=ViewConfig(enabled=False),
        )
        return (s,), {}

    def run(s: SeriesStore) -> None:
        s.ingest_step_async(0, [ti])
        s.wait_async()

    benchmark.pedantic(run, setup=setup, rounds=_DEFAULT_BENCH_ROUNDS, warmup_rounds=1)


def test_bench_async_ingest_phase1_stall_64mib(benchmark, tmp_path: Path) -> None:
    rng = np.random.default_rng(2027)
    arrays = [
        np.ascontiguousarray(rng.normal(0.0, 0.05, size=2 * 1024 * 1024).astype("<f4"))  # 8 MiB each
        for _ in range(8)
    ]
    inputs = [TensorInput(f"w{i}", arr) for i, arr in enumerate(arrays)]
    store = SeriesStore.create(
        tmp_path / "async_stall_64mib",
        segment_steps=64,
        view=ViewConfig(enabled=False),
    )
    step_id = 0

    def setup():
        nonlocal step_id
        store.wait_async()
        sid = step_id
        step_id += 1
        return (sid,), {}

    try:
        benchmark.pedantic(
            lambda sid: store.ingest_step_async(sid, inputs),
            setup=setup,
            rounds=_DEFAULT_BENCH_ROUNDS,
            warmup_rounds=1,
        )
    finally:
        store.wait_async()


@pytest.mark.parametrize("mode", ["single_4mib", "many_256_small"])
def test_bench_read_view_f32_materialization(
    benchmark, tmp_path: Path, preallocated_buffers: dict[str, Any], mode: str
) -> None:
    sdir = tmp_path / f"view_mat_{mode}"
    s = SeriesStore.create(
        sdir,
        segment_steps=4,
        view=ViewConfig(enabled=True, block_elems=65_536, dtypes=("f32",)),
    )
    if mode == "single_4mib":
        s.ingest_step(0, [TensorInput("w", preallocated_buffers["arr_f32_4m"])])
    else:
        s.ingest_step(0, preallocated_buffers["small_256"])
    s.flush()
    reopened = SeriesStore.open(sdir)
    benchmark(reopened.read_view, [0])


def test_bench_read_summary_many_tensors(
    benchmark, tmp_path: Path, preallocated_buffers: dict[str, Any]
) -> None:
    sdir = tmp_path / "sum_many"
    s = SeriesStore.create(sdir, segment_steps=4, view=ViewConfig(enabled=False))
    s.ingest_step(0, preallocated_buffers["small_256"])
    s.flush()
    reopened = SeriesStore.open(sdir)
    benchmark(reopened.read_summary, [0])


def test_bench_read_step_many_small_tensors(
    benchmark, tmp_path: Path, preallocated_buffers: dict[str, Any]
) -> None:
    sdir = tmp_path / "read_step_many"
    s = SeriesStore.create(sdir, segment_steps=4, view=ViewConfig(enabled=False))
    s.ingest_step(0, preallocated_buffers["small_256"])
    s.flush()
    reopened = SeriesStore.open(sdir)
    benchmark(reopened.read_step, 0)


def test_bench_native_zstd_compress(benchmark, preallocated_buffers: dict[str, Any]) -> None:
    benchmark(zstd_compress, preallocated_buffers["arr_f32_4m"], 3)


def test_bench_native_zstd_decompress(benchmark, preallocated_buffers: dict[str, Any]) -> None:
    benchmark(zstd_decompress, preallocated_buffers["zcomp_4m"])


@pytest.mark.parametrize("dtype", ["f32", "bf16"])
def test_bench_native_zipnn_compress(
    benchmark, preallocated_buffers: dict[str, Any], dtype: str
) -> None:
    arr = preallocated_buffers["arr_f32_4m" if dtype == "f32" else "arr_bf16_u16_4m"]
    benchmark(zipnn_compress_tensor, arr, dtype, 3)


@pytest.mark.parametrize("dtype", ["f32", "bf16"])
def test_bench_native_zipnn_decompress(
    benchmark, preallocated_buffers: dict[str, Any], dtype: str
) -> None:
    comp = preallocated_buffers["zn_f32_4m" if dtype == "f32" else "zn_bf16_2m"]
    benchmark(zipnn_decompress_tensor, comp, dtype)


@pytest.mark.parametrize("mode", ["keyframe", "delta_sub_prev", "derived_rne_bf16"])
def test_bench_encode_keyframe_vs_delta_vs_derived_rne(
    benchmark, tmp_path: Path, preallocated_buffers: dict[str, Any], mode: str
) -> None:
    w0 = TensorInput("w", preallocated_buffers["arr_f32_2m"])
    w1 = TensorInput("w", preallocated_buffers["arr_f32_2m_next"])
    d1 = TensorInput(
        "w",
        preallocated_buffers["arr_bf16_2m"],
        tensor_class="derived",
        dtype="bf16",
        shape=(_TWO_MIB_F32_ELEMS,),
    )
    counter = 0

    def setup():
        nonlocal counter
        if counter > 0:
            shutil.rmtree(tmp_path / f"enc_{mode}_{counter}", ignore_errors=True)
        counter += 1
        s = SeriesStore.create(
            tmp_path / f"enc_{mode}_{counter}",
            segment_steps=8,
            max_chain_depth=8,
            view=ViewConfig(enabled=False),
        )
        if mode == "delta_sub_prev":
            s.ingest_step(0, [w0])
            return (s, 1, [w1]), {}
        if mode == "derived_rne_bf16":
            return (s, 0, [w0, d1]), {}
        return (s, 0, [w0]), {}

    def run(s: SeriesStore, step_id: int, inputs: list[TensorInput]) -> None:
        s.ingest_step(step_id, inputs)
        s.flush()

    benchmark.pedantic(run, setup=setup, rounds=_DEFAULT_BENCH_ROUNDS, warmup_rounds=1)


def test_bench_safetensors_raw_read_and_write(
    benchmark, tmp_path: Path, preallocated_buffers: dict[str, Any]
) -> None:
    st_path = tmp_path / "bench_4mib.safetensors"
    tensors = {
        "w0": TensorInput("w0", preallocated_buffers["arr_f32_2m"]),
        "w1": TensorInput("w1", preallocated_buffers["arr_f32_2m_next"]),
    }
    io_safetensors.write_safetensors_raw(st_path, tensors)
    benchmark(io_safetensors.read_safetensors_raw, st_path)


def test_bench_safetensors_raw_write(
    benchmark, tmp_path: Path, preallocated_buffers: dict[str, Any]
) -> None:
    out_path = tmp_path / "bench_write.safetensors"
    tensors = {
        "w0": TensorInput("w0", preallocated_buffers["arr_f32_2m"]),
        "w1": TensorInput("w1", preallocated_buffers["arr_f32_2m_next"]),
    }
    benchmark(io_safetensors.write_safetensors_raw, out_path, tensors)


def test_bench_store_open_large_index(benchmark, tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    sdir = tmp_path / "large_idx"
    s = SeriesStore.create(sdir, segment_steps=16, view=ViewConfig(enabled=False))
    inputs = [
        TensorInput(f"layer.{i}.weight", np.ascontiguousarray(rng.normal(0.0, 0.01, size=64).astype("<f4")))
        for i in range(512)
    ]
    s.ingest_step(0, inputs)
    s.flush()
    del s
    benchmark(SeriesStore.open, sdir)


@pytest.mark.parametrize("target_step", [0, 8])
def test_bench_read_chain_depth_0_vs_8(
    benchmark, tmp_path: Path, preallocated_buffers: dict[str, Any], target_step: int
) -> None:
    sdir = tmp_path / f"chain_d{target_step}"
    s = SeriesStore.create(
        sdir,
        segment_steps=16,
        max_chain_depth=8,
        view=ViewConfig(enabled=False),
    )
    base = preallocated_buffers["arr_f32_2m"]
    for step in range(9):
        s.ingest_step(step, [TensorInput("w", np.ascontiguousarray(base + np.float32(step * 1e-4)))])
    s.flush()
    reopened = SeriesStore.open(sdir)
    benchmark(reopened.read_step, target_step)


@pytest.mark.parametrize("tensor_class", ["master", "derived"])
def test_bench_read_tensor_slice_lazy(
    benchmark, tmp_path: Path, tensor_class: str
) -> None:
    # 2M f32 elements = 8 MiB master (32 chunks of 64K) + bf16 derived RNE
    sdir = tmp_path / f"lazy_slice_{tensor_class}"
    s = SeriesStore.create(sdir, segment_steps=4, view=ViewConfig(enabled=False))
    rng = np.random.default_rng(55)
    w = torch.from_numpy(rng.normal(0.0, 0.05, size=2 * 1024 * 1024).astype(np.float32))
    d = w.to(torch.bfloat16)
    adapters.ingest_torch_checkpoint(s, 0, {("w", "master"): w, ("w", "derived"): d})
    s.flush()
    reopened = SeriesStore.open(sdir)
    # 1024 elems (4 KiB master / 2 KiB derived) near middle of 8 MiB multi-chunk block
    benchmark(reopened.read_tensor_slice, 0, "w", 1_000_000, 1_001_024, tensor_class=tensor_class)


@pytest.mark.parametrize("weighted", [False, True])
def test_bench_average_steps_streaming(
    benchmark, tmp_path: Path, weighted: bool
) -> None:
    sdir = tmp_path / f"avg_bench_{weighted}"
    s = SeriesStore.create(sdir, segment_steps=4, view=ViewConfig(enabled=False))
    rng = np.random.default_rng(19)
    base = torch.from_numpy(rng.normal(0.0, 0.05, size=300_000).astype(np.float32))
    for step in range(4):
        t = (base + step * 1e-3).to(torch.bfloat16)
        adapters.ingest_torch_checkpoint(s, step, {("w", "derived"): t})
    s.flush()
    reopened = SeriesStore.open(sdir)
    out_st = tmp_path / f"avg_out_{weighted}.safetensors"
    w_arg = [0.1, 0.2, 0.3, 0.4] if weighted else None
    benchmark(reopened.average_steps, [0, 1, 2, 3], out_st, weights=w_arg, tensor_class="derived")
