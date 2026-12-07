"""Phase 0 tests: selective reads, N-D chunk slicing, multi-file streaming, zero-copy pinned async handoff, and classifier."""

from __future__ import annotations

import gc
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from chronosdb import SeriesStore, TensorInput, ViewConfig, adapters
from chronosdb._core import _SealedPinnedBuffer
from chronosdb.integrations._classifier import (
    DefaultFrameworkClassifier,
    chronos_output_to_torch,
    decode_fqn_map_records,
    encode_fqn_map_records,
    torch_tensor_to_chronos_view,
)


def test_read_small_records_list_tensors_and_selective_derived_only(tmp_path: Path) -> None:
    store = SeriesStore.create(tmp_path / "p0_read", segment_steps=4, view=ViewConfig(enabled=False))

    w_f32 = torch.linspace(-2.0, 2.0, 128, dtype=torch.float32).reshape(8, 16)
    m_f32 = torch.full((8, 16), 0.25, dtype=torch.float32)

    for step in range(3):
        cur_f32 = w_f32 + step * 0.01
        cur_bf16 = cur_f32.to(torch.bfloat16)
        adapters.ingest_torch_checkpoint(
            store,
            step,
            {
                ("layer.weight", "master"): cur_f32,
                ("layer.weight", "derived"): cur_bf16,
                ("layer.weight", "m"): m_f32,
            },
            small_records={"cfg": f"step_{step}".encode()},
        )
    store.flush()

    smalls = store.read_small_records(1)
    assert smalls == {"cfg": b"step_1"}

    specs = store.list_step_tensors(2)
    assert {(s.name, s.tensor_class, s.dtype, s.shape) for s in specs} == {
        ("layer.weight", "master", "f32", (8, 16)),
        ("layer.weight", "derived", "bf16", (8, 16)),
        ("layer.weight", "m", "f32", (8, 16)),
    }

    # Read ONLY Derived without requesting Master (tests DERIVED_RNE fallback in decode_blocks_sharing_masters)
    selected = store.read_tensors(2, [("layer.weight", "derived"), ("layer.weight", "m")])
    assert len(selected) == 2
    assert selected[0].tensor_class == "derived"
    exp_bf16 = (w_f32 + 0.02).to(torch.bfloat16)
    assert torch.equal(selected[0].to_torch().view(torch.uint16), exp_bf16.view(torch.uint16))
    assert torch.equal(selected[1].to_torch(), m_f32)


def test_read_tensor_nd_slice_multichunk_and_edge_cases(tmp_path: Path) -> None:
    store = SeriesStore.create(tmp_path / "p0_nd", segment_steps=4, view=ViewConfig(enabled=False))

    # Multi-chunk 2D tensor (300 x 256 = 76,800 > 65,536 chunk_elems)
    t2d = torch.arange(300 * 256, dtype=torch.float32).reshape(300, 256)
    t2d_bf16 = t2d.to(torch.bfloat16)
    # Inject special NaN and -0.0 bit patterns near chunk boundary
    raw_u16 = t2d_bf16.view(torch.uint16).clone()
    raw_u16[255, 10] = 0x8000  # -0.0
    raw_u16[256, 12] = 0x7FC1  # payload NaN
    t2d_bf16 = raw_u16.view(torch.bfloat16)

    t3d = torch.arange(4 * 5 * 6, dtype=torch.int32).reshape(4, 5, 6)
    t4d = torch.arange(2 * 3 * 4 * 5, dtype=torch.int16).reshape(2, 3, 4, 5)

    adapters.ingest_torch_checkpoint(
        store,
        0,
        {
            ("w", "master"): t2d,
            ("w", "derived"): t2d_bf16,
            ("t3d", "buffer"): t3d,
            ("t4d", "buffer"): t4d,
        },
    )
    # Step 1 updates slightly to exercise SUB_PREV in slice path
    adapters.ingest_torch_checkpoint(
        store,
        1,
        {
            ("w", "master"): t2d + 1.0,
            ("w", "derived"): t2d_bf16,
            ("t3d", "buffer"): t3d + 2,
            ("t4d", "buffer"): t4d,
        },
    )
    store.flush()

    # 2D cross-chunk column slice on Derived bf16 preserving special bits
    out_2d = store.read_tensor_nd_slice(1, "w", [250, 5], [12, 16], tensor_class="derived")
    assert out_2d.shape == (12, 16)
    got_2d = out_2d.to_torch()
    exp_2d = t2d_bf16[250:262, 5:21]
    assert torch.equal(got_2d.view(torch.uint16), exp_2d.view(torch.uint16))

    # 3D slice across WAL/segment
    out_3d = store.read_tensor_nd_slice(1, "t3d", [1, 2, 1], [2, 2, 4], tensor_class="buffer")
    assert torch.equal(out_3d.to_torch(), (t3d + 2)[1:3, 2:4, 1:5])

    # 4D slice
    out_4d = store.read_tensor_nd_slice(0, "t4d", [0, 1, 1, 2], [2, 2, 2, 3], tensor_class="buffer")
    assert torch.equal(out_4d.to_torch(), t4d[0:2, 1:3, 1:3, 2:5])

    # Zero-length dim
    out_empty = store.read_tensor_nd_slice(0, "t3d", [1, 1, 1], [0, 2, 2], tensor_class="buffer")
    assert out_empty.shape == (0, 2, 2)
    assert out_empty.array.size == 0

    with pytest.raises(Exception, match="out of bounds"):
        store.read_tensor_nd_slice(0, "t3d", [3, 0, 0], [2, 1, 1], tensor_class="buffer")


def test_ingest_multi_file_ranges(tmp_path: Path) -> None:
    shard0 = tmp_path / "shard0.safetensors"
    shard1 = tmp_path / "shard1.safetensors"
    t0 = torch.randn(16, 16, dtype=torch.float32)
    t1 = torch.randn(8, 32, dtype=torch.float32).to(torch.bfloat16)
    save_file({"a": t0}, str(shard0))
    save_file({"b": t1}, str(shard1))

    import json

    def parse_offsets(path: Path) -> dict[str, tuple[int, int, str, list[int]]]:
        with path.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        out = {}
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            s, e = v["data_offsets"]
            dt = {"F32": "f32", "BF16": "bf16"}[v["dtype"]]
            out[k] = (base + s, e - s, dt, v["shape"])
        return out

    m0 = parse_offsets(shard0)
    m1 = parse_offsets(shard1)
    entries = [
        ("a", "master", m0["a"][2], m0["a"][3], 0, m0["a"][0], m0["a"][1]),
        ("b", "master", m1["b"][2], m1["b"][3], 1, m1["b"][0], m1["b"][1]),
    ]

    store = SeriesStore.create(tmp_path / "multi_store", segment_steps=4)
    store._core.ingest_multi_file_ranges(0, [shard0, shard1], entries, [("meta", b"ok")])
    got = store.read_tensors(0, [("a", "master"), ("b", "master")])
    assert torch.equal(got[0].to_torch(), t0)
    assert torch.equal(got[1].to_torch().view(torch.uint16), t1.view(torch.uint16))
    assert store.read_small_records(0) == {"meta": b"ok"}


def test_zero_copy_pinned_handoff_async_overwrite_and_pool_recycle(tmp_path: Path) -> None:
    store = SeriesStore.create(tmp_path / "pinned_async", segment_steps=4, view=ViewConfig(enabled=False))

    w = torch.arange(4096, dtype=torch.float32).reshape(64, 64)
    w_bf16 = w.to(torch.bfloat16)
    snap_w = w.clone()
    snap_bf16 = w_bf16.clone()

    with adapters.PinnedBufferPool(max_bytes=1024 * 1024, pin_memory=False) as pool:
        adapters.ingest_torch_checkpoint_async(
            store,
            0,
            {("w", "master"): w, ("w", "derived"): w_bf16},
            non_blocking=True,
            pinned_pool=pool,
            zero_copy_pinned=True,
        )
        # Immediately overwrite caller tensors in-place!
        w.fill_(-999.0)
        w_bf16.fill_(123.0)

        store.wait_async()
        # Force Python ref cleanup if any CPython cyclic refs exist; __del__ releases immediately.
        assert pool.idle_bytes > 0
        hits_before = pool.hits

        w2 = torch.ones(64, 64, dtype=torch.float32) * 7.0
        w2_bf16 = w2.to(torch.bfloat16)
        adapters.ingest_torch_checkpoint_async(
            store,
            1,
            {("w", "master"): w2, ("w", "derived"): w2_bf16},
            non_blocking=True,
            pinned_pool=pool,
            zero_copy_pinned=True,
        )
        store.wait_async()
        assert pool.hits > hits_before

    got0, _ = adapters.read_torch_checkpoint(store, 0)
    assert torch.equal(got0[("w", "master")], snap_w)
    assert torch.equal(got0[("w", "derived")].view(torch.uint16), snap_bf16.view(torch.uint16))


def test_classifier_megatron_dcp_collisions_and_fp8_roundtrip(tmp_path: Path) -> None:
    items = [
        ("optimizer.fp32_from_fp16_params.layers.0.weight", torch.ones(4, 4, dtype=torch.float32)),
        ("model.layers.0.weight", torch.ones(4, 4, dtype=torch.bfloat16)),
        ("optim.state.layers.0.weight.exp_avg", torch.zeros(4, 4, dtype=torch.float32)),
        ("optim.state.layers.0.weight.exp_avg_sq", torch.ones(4, 4, dtype=torch.float32)),
        ("model.rotary_emb.inv_freq", torch.ones(8, dtype=torch.float32)),
        # Collision on canonical ("dup.w", "master")
        ("model.dup.w", torch.ones(2, 2, dtype=torch.float32)),
        ("dup.w", torch.zeros(2, 2, dtype=torch.float32)),
    ]
    cls = DefaultFrameworkClassifier(buffer_names={"model.rotary_emb.inv_freq"})
    mapped = cls.classify_batch(items)

    assert mapped["optimizer.fp32_from_fp16_params.layers.0.weight"].canonical_name == "layers.0.weight"
    assert mapped["optimizer.fp32_from_fp16_params.layers.0.weight"].tensor_class == "master"
    assert mapped["model.layers.0.weight"].canonical_name == "layers.0.weight"
    assert mapped["model.layers.0.weight"].tensor_class == "derived"
    assert mapped["optim.state.layers.0.weight.exp_avg"].tensor_class == "m"
    assert mapped["optim.state.layers.0.weight.exp_avg_sq"].tensor_class == "v"
    assert mapped["model.rotary_emb.inv_freq"].tensor_class == "buffer"

    pair_a = (mapped["model.dup.w"].canonical_name, mapped["model.dup.w"].tensor_class)
    pair_b = (mapped["dup.w"].canonical_name, mapped["dup.w"].tensor_class)
    assert pair_a != pair_b

    recs = encode_fqn_map_records(mapped)
    fqn_map, _ext = decode_fqn_map_records(recs)
    assert fqn_map["model.layers.0.weight"] == ("layers.0.weight", "derived")

    # FP8 roundtrip if supported in this PyTorch build
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    if fp8_dt is not None:
        raw_u8 = torch.arange(16, dtype=torch.uint8).reshape(4, 4)
        fp8_t = raw_u8.view(fp8_dt)
        view_t, ext_name = torch_tensor_to_chronos_view(fp8_t)
        assert ext_name == "float8_e4m3fn"
        assert view_t.dtype == torch.uint8

        s = SeriesStore.create(tmp_path / "fp8_store", segment_steps=4)
        fp8_cls = cls.classify_batch([("fp8_w", fp8_t)])
        s.ingest_step(
            0,
            [TensorInput("fp8_w", view_t.numpy(), tensor_class="master", dtype="u8", shape=(4, 4))],
            small_records=encode_fqn_map_records(fp8_cls),
        )
        _fmap, ext_map = decode_fqn_map_records(s.read_small_records(0))
        out = s.read_tensors(0, [("fp8_w", "master")])[0]
        restored = chronos_output_to_torch(out, ext_map[("fp8_w", "master")])
        assert restored.dtype == fp8_dt
        assert torch.equal(restored.view(torch.uint8), raw_u8)
        assert np.array_equal(out.array, raw_u8.numpy())


def test_sealed_pinned_buffer_soundness_rejects_spoofing_mutable_double_use_and_early_release(
    tmp_path: Path,
) -> None:
    store = SeriesStore.create(tmp_path / "sound_store", segment_steps=4, view=ViewConfig(enabled=False))

    # 1. Duck-type spoofing (_chronos_pinned_sealed + temporary @property _mv) must be rejected.
    class _SpoofPinned:
        _chronos_pinned_sealed = True

        @property
        def _mv(self) -> bytearray:
            return bytearray(64)

    with pytest.raises(TypeError):
        store._core.ingest_step_async(0, [("spoof", "master", "f32", [16], _SpoofPinned())], None)

    # 2. Writable buffers (bytearray, writable ndarray, memoryview(bytearray)) must be rejected.
    with pytest.raises(TypeError):
        _SealedPinnedBuffer(bytearray(64))
    with pytest.raises(TypeError):
        _SealedPinnedBuffer(memoryview(bytearray(64)))
    writable_arr = np.arange(16, dtype=np.float32)
    with pytest.raises(ValueError, match="read-only"):
        _SealedPinnedBuffer(writable_arr)

    # 3. Calling release(), del, pool.clear(), and gc.collect() right after ingest_step_async
    #    must remain completely safe because Rust already owns the pinned Py_buffer export.
    expected = torch.arange(2048, dtype=torch.float32).reshape(32, 64)
    pool = adapters.PinnedBufferPool(max_bytes=1024 * 1024, pin_memory=False)
    ro_arr = np.ascontiguousarray(expected.numpy()).copy()
    ro_arr.flags.writeable = False
    sealed = _SealedPinnedBuffer(ro_arr)
    assert sealed.nbytes == expected.numel() * expected.element_size()
    assert not sealed.consumed
    store._core.ingest_step_async(0, [("w", "master", "f32", [32, 64], sealed)], None)
    assert sealed.consumed
    sealed.release()
    del sealed
    pool.clear()
    gc.collect()
    store.wait_async()

    got = store.read_tensors(0, [("w", "master")])[0].to_torch()
    assert torch.equal(got, expected)

    # 4. Double-use of the same _SealedPinnedBuffer fails cleanly and recycles unused slots.
    t_tensor = torch.ones(16, 16, dtype=torch.float32)
    dst, slot, raw_u8, nbytes = pool._acquire_raw((16, 16), torch.float32)
    assert slot is not None and raw_u8 is not None
    dst.copy_(t_tensor)
    np_ro = raw_u8[:nbytes].numpy()
    np_ro.flags.writeable = False
    reused = _SealedPinnedBuffer(np_ro, pool, slot)
    del dst, raw_u8, np_ro
    store._core.ingest_step_async(1, [("w1", "master", "f32", [16, 16], reused)], None)
    store.wait_async()
    idle_after_first = pool.idle_bytes
    assert idle_after_first == nbytes

    with pytest.raises(ValueError, match="already been consumed or released"):
        store._core.ingest_step_async(2, [("w1", "master", "f32", [16, 16], reused)], None)

    # 5. Mid-batch validation error recycles already-taken sealed slots instead of leaking.
    dst2, slot2, raw_u8_2, nbytes2 = pool._acquire_raw((16, 16), torch.float32)
    assert slot2 is not None and raw_u8_2 is not None
    dst2.copy_(t_tensor)
    np_ro2 = raw_u8_2[:nbytes2].numpy()
    np_ro2.flags.writeable = False
    sealed2 = _SealedPinnedBuffer(np_ro2, pool, slot2)
    del dst2, raw_u8_2, np_ro2
    pool._freelist.clear()
    pool._idle_bytes = 0

    with pytest.raises(ValueError):
        store._core.ingest_step_async(
            2,
            [
                ("ok", "master", "f32", [16, 16], sealed2),
                ("bad", "master", "f32", [4, 4], b"too_short"),
            ],
            None,
        )
    gc.collect()
    assert pool.idle_bytes == nbytes2
    pool.clear()
    store.close()


def test_consecutive_zero_copy_pinned_without_wait_and_cpu_exception_no_leak(tmp_path: Path) -> None:
    store = SeriesStore.create(tmp_path / "consec_pinned", segment_steps=4, view=ViewConfig(enabled=False))

    with adapters.PinnedBufferPool(max_bytes=2 * 1024 * 1024, pin_memory=False) as pool:
        refs: dict[int, torch.Tensor] = {}
        for step in range(3):
            w = torch.full((32, 32), float(step + 1), dtype=torch.float32)
            refs[step] = w.clone()
            adapters.ingest_torch_checkpoint_async(
                store,
                step,
                {("w", "master"): w},
                non_blocking=True,
                pinned_pool=pool,
                zero_copy_pinned=True,
            )
            w.fill_(-1.0)
        store.wait_async()
        assert pool.hits > 0
        assert pool.idle_bytes == pool.allocated_bytes

        # Pre-submit failure on second tensor in CPU branch must NOT leak first slot
        with pytest.raises(ValueError, match="unsupported torch.dtype"):
            adapters._prepare_torch_checkpoint_inputs(
                {
                    ("ok", "master"): torch.ones((16, 16), dtype=torch.float32),
                    ("bad", "master"): torch.ones((4, 4), dtype=torch.complex64),
                },
                default_tensor_class="master",
                non_blocking=True,
                pinned_pool=pool,
                transfer_pinned_for_async=True,
            )
        assert pool.idle_bytes == pool.allocated_bytes

    for step, exp in refs.items():
        got = store.read_tensors(step, [("w", "master")])[0].to_torch()
        assert torch.equal(got, exp)

    # Simulate pin_memory=True pool with CPU tensors: CPU branch skips PinnedBufferPool
    pool_pinned = adapters.PinnedBufferPool(max_bytes=1024 * 1024, pin_memory=False)
    pool_pinned._pin_memory = True
    misses_before = pool_pinned.misses
    adapters.ingest_torch_checkpoint_async(
        store,
        10,
        {("w", "master"): torch.ones((32, 32), dtype=torch.float32)},
        non_blocking=True,
        pinned_pool=pool_pinned,
        zero_copy_pinned=True,
    )
    store.wait_async()
    assert pool_pinned.misses == misses_before
    pool_pinned.clear()
    store.close()


def test_sync_ingest_step_supports_sealed_pinned_buffer(tmp_path: Path) -> None:
    store = SeriesStore.create(tmp_path / "sync_sealed", segment_steps=4, view=ViewConfig(enabled=False))
    pool = adapters.PinnedBufferPool(max_bytes=1024 * 1024, pin_memory=False)
    expected = torch.arange(1024, dtype=torch.float32).reshape(32, 32)
    dst, slot, raw_u8, nbytes = pool._acquire_raw((32, 32), torch.float32)
    assert slot is not None and raw_u8 is not None
    dst.copy_(expected)
    np_ro = raw_u8[:nbytes].numpy()
    np_ro.flags.writeable = False
    sealed = _SealedPinnedBuffer(np_ro, pool, slot)
    del dst, raw_u8, np_ro

    written = store._core.ingest_step(0, [("w", "master", "f32", [32, 32], sealed)], None)
    assert written > 0
    assert sealed.consumed
    gc.collect()
    assert pool.idle_bytes == nbytes

    with pytest.raises(ValueError, match="already been consumed or released"):
        store._core.ingest_step(1, [("w", "master", "f32", [32, 32], sealed)], None)

    got = store.read_tensors(0, [("w", "master")])[0].to_torch()
    assert torch.equal(got, expected)
    pool.clear()
    store.close()


def test_read_tensor_nd_slice_0d_1d_full_and_fallback(tmp_path: Path) -> None:
    store = SeriesStore.create(tmp_path / "nd_edges", segment_steps=4, view=ViewConfig(enabled=False))
    s0 = torch.tensor(3.5, dtype=torch.float32)
    v1 = torch.arange(32, dtype=torch.float32)
    # Force Fallback plan in multi-step slice by changing shape between steps or using 0-D/1-D
    adapters.ingest_torch_checkpoint(store, 0, {("s0", "master"): s0, ("v1", "master"): v1})

    out0 = store.read_tensor_nd_slice(0, "s0", [], [], tensor_class="master")
    assert out0.shape == ()
    assert torch.equal(out0.to_torch(), s0)

    out1_part = store.read_tensor_nd_slice(0, "v1", [5], [10], tensor_class="master")
    assert torch.equal(out1_part.to_torch(), v1[5:15])

    out1_full = store.read_tensor_nd_slice(0, "v1", [0], [32], tensor_class="master")
    assert torch.equal(out1_full.to_torch(), v1)
    store.close()


def test_classifier_iterative_prefix_and_no_false_positive_m_v_layers() -> None:
    cls = DefaultFrameworkClassifier(buffer_names={"app.model.model.rotary.inv_freq"})
    items = [
        ("app.model.model.layers.0.weight", torch.ones(4, 4, dtype=torch.bfloat16)),
        ("master:model.module.layers.0.weight", torch.ones(4, 4, dtype=torch.float32)),
        ("app.optim.state.model.layers.0.weight.exp_avg", torch.zeros(4, 4, dtype=torch.float32)),
        ("app.optim.state.model.layers.0.weight.exp_avg_sq", torch.ones(4, 4, dtype=torch.float32)),
        ("app.model.model.rotary.inv_freq", torch.ones(4, dtype=torch.float32)),
        ("v.weight", torch.ones(2, 2, dtype=torch.float32)),
        ("m.weight", torch.ones(2, 2, dtype=torch.float32)),
        ("derived.weight", torch.ones(2, 2, dtype=torch.float32)),
    ]
    mapped = cls.classify_batch(items)
    assert mapped["app.model.model.layers.0.weight"].canonical_name == "layers.0.weight"
    assert mapped["app.model.model.layers.0.weight"].tensor_class == "derived"
    assert mapped["master:model.module.layers.0.weight"].canonical_name == "layers.0.weight"
    assert mapped["master:model.module.layers.0.weight"].tensor_class == "master"
    assert mapped["app.optim.state.model.layers.0.weight.exp_avg"].canonical_name == "layers.0.weight"
    assert mapped["app.optim.state.model.layers.0.weight.exp_avg"].tensor_class == "m"
    assert mapped["app.optim.state.model.layers.0.weight.exp_avg_sq"].canonical_name == "layers.0.weight"
    assert mapped["app.optim.state.model.layers.0.weight.exp_avg_sq"].tensor_class == "v"
    assert mapped["app.model.model.rotary.inv_freq"].canonical_name == "rotary.inv_freq"
    assert mapped["app.model.model.rotary.inv_freq"].tensor_class == "buffer"
    assert mapped["v.weight"].tensor_class == "master"
    assert mapped["m.weight"].tensor_class == "master"
    assert mapped["derived.weight"].tensor_class == "master"
