"""Integration tests for ChronosDB v2.2 primitives: read_tensor_slice (B2), prune_steps (B6), average_steps (B7)."""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from chronosdb import ChronosStateError, SeriesStore, TensorInput, ViewConfig, adapters


def _mp_slice_worker(args: tuple[str, int, str, int, int, str]) -> bytes:
    path, step_id, name, start, end, tc = args
    s = SeriesStore.open(path)
    out = s.read_tensor_slice(step_id, name, start, end, tensor_class=tc)
    return out.raw_bytes()


def test_read_tensor_slice_across_chunks_chains_and_derived_rne(tmp_path: Path) -> None:
    series_dir = tmp_path / "slice_series"
    # > 2 * 65536 elements so multiple chunks are exercised.
    n_elems = 150_000
    rng = np.random.default_rng(42)

    store = SeriesStore.create(
        series_dir,
        segment_steps=4,
        max_chain_depth=4,
        view=ViewConfig(enabled=False),
    )

    expected_steps: dict[int, dict[str, torch.Tensor]] = {}
    base_w = torch.from_numpy(rng.normal(0.0, 0.02, size=(300, 500)).astype(np.float32))
    base_m = torch.from_numpy(rng.normal(0.0, 1e-4, size=(300, 500)).astype(np.float32))

    for step in range(5):
        w_f32 = (base_w + step * 1e-3).contiguous()
        w_bf16 = w_f32.to(torch.bfloat16)
        # Inject one bit-exact exception on step 3 inside the slice range
        if step == 3:
            flat_u16 = w_bf16.view(-1).view(torch.uint16).clone()
            flat_u16[70_000] = 0x7FC1  # non-standard NaN payload
            w_bf16 = flat_u16.view(torch.bfloat16).reshape(300, 500)
        m_f32 = (base_m + step * 5e-5).contiguous()
        expected_steps[step] = {"w_f32": w_f32, "w_bf16": w_bf16, "m_f32": m_f32}
        adapters.ingest_torch_checkpoint(
            store,
            step,
            {
                ("layer.weight", "master"): w_f32,
                ("layer.weight", "derived"): w_bf16,
                ("layer.weight", "m"): m_f32,
            },
        )
    store.flush()
    del store

    reopened = SeriesStore.open(series_dir)
    blocks = reopened.inspect_blocks()
    derived_blocks = [b for b in blocks if b["tensor_class"] == "derived"]
    master_blocks = [b for b in blocks if b["tensor_class"] == "master"]
    assert len(derived_blocks) == 5
    # Paired master+derived uses DERIVED_RNE (pred_mode=none, depth=0), while master exercises delta chains
    assert all(b["pred_mode"] == "none" and b["chain_depth"] == 0 for b in derived_blocks)
    assert any(b["pred_mode"] in ("sub_prev", "sub_keyframe") and b["chain_depth"] > 0 for b in master_blocks)
    spans = [
        (0, 100),
        (65_500, 65_600),  # crosses chunk 0 -> chunk 1 boundary
        (65_536, 131_072),  # exact chunk 1
        (60_000, 140_000),  # spans 3 chunks + hits derived exception at 70_000
        (n_elems - 17, n_elems),
        (50, 50),  # empty slice
    ]
    for step in (0, 3, 4):
        for s_idx, e_idx in spans:
            got_master = adapters.read_torch_slice(
                reopened, step, "layer.weight", s_idx, e_idx, tensor_class="master"
            )
            exp_master = expected_steps[step]["w_f32"].view(-1)[s_idx:e_idx]
            assert torch.equal(got_master.view(torch.uint32), exp_master.view(torch.uint32))

            got_derived = adapters.read_torch_slice(
                reopened, step, "layer.weight", s_idx, e_idx, tensor_class="derived"
            )
            exp_derived = expected_steps[step]["w_bf16"].view(-1)[s_idx:e_idx]
            assert got_derived.dtype == torch.bfloat16
            assert torch.equal(got_derived.view(torch.uint16), exp_derived.view(torch.uint16))

            got_m = adapters.read_torch_slice(
                reopened, step, "layer.weight", s_idx, e_idx, tensor_class="m"
            )
            exp_m = expected_steps[step]["m_f32"].view(-1)[s_idx:e_idx]
            assert torch.equal(got_m.view(torch.uint32), exp_m.view(torch.uint32))

    # Multi-process concurrent slice test (simulates B2)
    ctx = mp.get_context("spawn")
    tasks = [
        (str(series_dir), 3, "layer.weight", i * 10_000, (i + 1) * 10_000, "derived")
        for i in range(8)
    ]
    with ctx.Pool(processes=4) as pool:
        results = pool.map(_mp_slice_worker, tasks)
    for i, raw in enumerate(results):
        exp = (
            expected_steps[3]["w_bf16"]
            .view(-1)[i * 10_000 : (i + 1) * 10_000]
            .view(torch.uint16)
            .numpy()
            .tobytes()
        )
        assert raw == exp


def test_prune_steps_rebases_chains_and_reclaims_space(tmp_path: Path) -> None:
    series_dir = tmp_path / "prune_series"
    rng = np.random.default_rng(7)
    store = SeriesStore.create(
        series_dir,
        segment_steps=4,
        max_chain_depth=8,
        view=ViewConfig(enabled=True, block_elems=1024, view_keyframe=4, dtypes=("f32",)),
    )

    saved: dict[int, dict[str, torch.Tensor]] = {}
    base = torch.from_numpy(rng.normal(0.0, 0.05, size=(128, 256)).astype(np.float32))
    for step in range(15):
        w = (base + step * 1e-4).contiguous()
        d = w.to(torch.bfloat16)
        m = (w * 0.01).contiguous()
        v = (w * w * 0.001).contiguous()
        saved[step] = {"w": w, "d": d, "m": m, "v": v}
        adapters.ingest_torch_checkpoint(
            store,
            step,
            {
                ("proj.weight", "master"): w,
                ("proj.weight", "derived"): d,
                ("proj.weight", "m"): m,
                ("proj.weight", "v"): v,
            },
            small_records={"meta": f"step-{step}".encode()},
        )
    store.flush()
    bytes_before = store.storage_breakdown()["total_bytes"]

    # Keep every 5th step (0, 5, 10) + final 14 -> breaks delta chains in segments!
    keep = [0, 5, 10, 14]
    rep = store.prune_steps(keep)
    assert rep.kept_steps == 4
    assert rep.removed_steps == 11
    assert rep.rebased_blocks > 0
    assert rep.rebased_views > 0
    assert rep.rewritten_segments > 0
    assert rep.bytes_rewritten > 0
    assert rep.bytes_reclaimed > 0
    assert store.step_ids == keep

    # Full CRC32C / xxh3_64 integrity check
    ver = store.verify()
    assert ver.n_steps == 4

    # Reopen from disk and check bit-exact reconstruction of every surviving step + View/Summary post-prune
    del store
    reopened = SeriesStore.open(series_dir)
    assert reopened.step_ids == keep
    bytes_after = reopened.storage_breakdown()["total_bytes"]
    assert bytes_after < bytes_before

    with pytest.raises(ChronosStateError, match="step 1 not found"):
        reopened.read_step(1)

    views_post = reopened.read_view(keep)
    sums_post = reopened.read_summary(keep)
    assert set(views_post.keys()) == set(keep)
    assert set(sums_post.keys()) == set(keep)

    for sid in keep:
        assert views_post[sid]["proj.weight"].shape == (128, 256)
        assert views_post[sid]["proj.weight"].dtype == np.float32
        exp_norm = float(torch.linalg.vector_norm(saved[sid]["w"].to(torch.float64)).item())
        assert sums_post[sid]["proj.weight"].w_norm == pytest.approx(exp_norm, rel=1e-6)
        tensors, smalls = adapters.read_torch_checkpoint(reopened, sid)
        assert smalls == {"meta": f"step-{sid}".encode()}
        assert torch.equal(tensors[("proj.weight", "master")].view(torch.uint32), saved[sid]["w"].view(torch.uint32))
        assert torch.equal(tensors[("proj.weight", "derived")].view(torch.uint16), saved[sid]["d"].view(torch.uint16))
        assert torch.equal(tensors[("proj.weight", "m")].view(torch.uint32), saved[sid]["m"].view(torch.uint32))
        assert torch.equal(tensors[("proj.weight", "v")].view(torch.uint32), saved[sid]["v"].view(torch.uint32))

    # Continue ingesting a new step after pruning and verify bit-exact readback
    next_w = (base + 20 * 1e-4).contiguous()
    next_d = next_w.to(torch.bfloat16)
    next_m = (next_w * 0.01).contiguous()
    next_v = (next_w * next_w * 0.001).contiguous()
    adapters.ingest_torch_checkpoint(
        reopened,
        20,
        {
            ("proj.weight", "master"): next_w,
            ("proj.weight", "derived"): next_d,
            ("proj.weight", "m"): next_m,
            ("proj.weight", "v"): next_v,
        },
    )
    reopened.flush()
    assert reopened.step_ids == [0, 5, 10, 14, 20]
    assert reopened.verify().n_steps == 5
    t20, _ = adapters.read_torch_checkpoint(reopened, 20)
    assert torch.equal(t20[("proj.weight", "master")].view(torch.uint32), next_w.view(torch.uint32))
    assert torch.equal(t20[("proj.weight", "derived")].view(torch.uint16), next_d.view(torch.uint16))
    assert torch.equal(t20[("proj.weight", "m")].view(torch.uint32), next_m.view(torch.uint32))
    assert torch.equal(t20[("proj.weight", "v")].view(torch.uint32), next_v.view(torch.uint32))


def _rne_f64_to_bf16_u16(arr_f64: np.ndarray) -> np.ndarray:
    """Strict IEEE-754 RNE directly from float64 bits to bfloat16 uint16 (no f32 double rounding)."""
    bits = np.ascontiguousarray(arr_f64, dtype=np.float64).view(np.uint64)
    sign = ((bits >> 48) & np.uint64(0x8000)).astype(np.uint16)
    exp = ((bits >> 52) & np.uint64(0x7FF)).astype(np.int32)
    mant = bits & np.uint64(0x000F_FFFF_FFFF_FFFF)

    out = np.empty(bits.shape, dtype=np.uint16)
    flat_sign = sign.ravel()
    flat_exp = exp.ravel()
    flat_mant = mant.ravel()
    flat_out = out.ravel()

    is_special = flat_exp == 0x7FF
    is_inf = is_special & (flat_mant == 0)
    is_nan = is_special & (flat_mant != 0)
    flat_out[is_inf] = flat_sign[is_inf] | np.uint16(0x7F80)
    flat_out[is_nan] = flat_sign[is_nan] | np.uint16(0x7FC0) | (flat_mant[is_nan] >> 45).astype(np.uint16)

    b_exp = flat_exp - 896
    is_ovf = (~is_special) & (b_exp >= 255)
    flat_out[is_ovf] = flat_sign[is_ovf] | np.uint16(0x7F80)

    is_norm = (~is_special) & (b_exp >= 1) & (b_exp < 255)
    if np.any(is_norm):
        q = flat_mant[is_norm] >> 45
        rem = flat_mant[is_norm] & np.uint64(0x0000_1FFF_FFFF_FFFF)
        half = np.uint64(1 << 44)
        round_up = (rem > half) | ((rem == half) & ((q & 1) == 1))
        b_bits = ((b_exp[is_norm].astype(np.uint32) << 7) | q.astype(np.uint32)) + round_up.astype(np.uint32)
        flat_out[is_norm] = flat_sign[is_norm] | b_bits.astype(np.uint16)

    is_under = (~is_special) & (b_exp < -7)
    flat_out[is_under] = flat_sign[is_under]

    is_sub = (~is_special) & (b_exp >= -7) & (b_exp <= 0)
    if np.any(is_sub):
        sig = np.uint64(1 << 52) | flat_mant[is_sub]
        shift = (46 - b_exp[is_sub]).astype(np.uint64)
        q = sig >> shift
        half = np.uint64(1) << (shift - np.uint64(1))
        rem = sig & ((np.uint64(1) << shift) - np.uint64(1))
        round_up = (rem > half) | ((rem == half) & ((q & 1) == 1))
        flat_out[is_sub] = flat_sign[is_sub] | (q + round_up.astype(np.uint64)).astype(np.uint16)

    return out


def _rne_f64_to_fp16_u16(arr_f64: np.ndarray) -> np.ndarray:
    """Strict IEEE-754 RNE directly from float64 bits to float16 uint16 (no f32 double rounding)."""
    bits = np.ascontiguousarray(arr_f64, dtype=np.float64).view(np.uint64)
    sign = ((bits >> 48) & np.uint64(0x8000)).astype(np.uint16)
    exp = ((bits >> 52) & np.uint64(0x7FF)).astype(np.int32)
    mant = bits & np.uint64(0x000F_FFFF_FFFF_FFFF)

    out = np.empty(bits.shape, dtype=np.uint16)
    flat_sign = sign.ravel()
    flat_exp = exp.ravel()
    flat_mant = mant.ravel()
    flat_out = out.ravel()

    is_special = flat_exp == 0x7FF
    is_inf = is_special & (flat_mant == 0)
    is_nan = is_special & (flat_mant != 0)
    flat_out[is_inf] = flat_sign[is_inf] | np.uint16(0x7C00)
    flat_out[is_nan] = flat_sign[is_nan] | np.uint16(0x7E00) | (flat_mant[is_nan] >> 42).astype(np.uint16)

    h_exp = flat_exp - 1008
    is_ovf = (~is_special) & (h_exp >= 31)
    flat_out[is_ovf] = flat_sign[is_ovf] | np.uint16(0x7C00)

    is_norm = (~is_special) & (h_exp >= 1) & (h_exp < 31)
    if np.any(is_norm):
        q = flat_mant[is_norm] >> 42
        rem = flat_mant[is_norm] & np.uint64(0x0000_03FF_FFFF_FFFF)
        half = np.uint64(1 << 41)
        round_up = (rem > half) | ((rem == half) & ((q & 1) == 1))
        h_bits = ((h_exp[is_norm].astype(np.uint32) << 10) | q.astype(np.uint32)) + round_up.astype(np.uint32)
        flat_out[is_norm] = flat_sign[is_norm] | h_bits.astype(np.uint16)

    is_under = (~is_special) & (h_exp < -10)
    flat_out[is_under] = flat_sign[is_under]

    is_sub = (~is_special) & (h_exp >= -10) & (h_exp <= 0)
    if np.any(is_sub):
        sig = np.uint64(1 << 52) | flat_mant[is_sub]
        shift = (43 - h_exp[is_sub]).astype(np.uint64)
        q = sig >> shift
        half = np.uint64(1) << (shift - np.uint64(1))
        rem = sig & ((np.uint64(1) << shift) - np.uint64(1))
        round_up = (rem > half) | ((rem == half) & ((q & 1) == 1))
        flat_out[is_sub] = flat_sign[is_sub] | (q + round_up.astype(np.uint64)).astype(np.uint16)

    return out


def test_average_steps_streaming_matches_fp64_reference(tmp_path: Path) -> None:
    series_dir = tmp_path / "avg_series"
    rng = np.random.default_rng(99)
    store = SeriesStore.create(
        series_dir,
        segment_steps=5,
        view=ViewConfig(enabled=False),
    )

    bf16_list: list[torch.Tensor] = []
    f32_list: list[torch.Tensor] = []
    base = torch.from_numpy(rng.normal(0.0, 0.1, size=(120, 600)).astype(np.float32))
    for step in range(10):
        t_f32 = (base + step * 0.01).contiguous()
        t_bf16 = t_f32.to(torch.bfloat16)
        bf16_list.append(t_bf16)
        f32_list.append(t_f32)
        adapters.ingest_torch_checkpoint(
            store,
            step,
            {
                ("a.weight", "derived"): t_bf16,
                ("b.bias", "derived"): t_f32,
            },
        )
    store.flush()

    out_st = tmp_path / "merged.safetensors"
    rep = store.average_steps(list(range(10)), out_st, tensor_class="derived")
    assert rep.n_steps == 10
    assert rep.n_tensors == 2
    assert out_st.exists()
    assert rep.output_bytes == out_st.stat().st_size

    loaded = load_file(str(out_st))
    assert set(loaded.keys()) == {"a.weight", "b.bias"}
    assert loaded["a.weight"].dtype == torch.bfloat16
    assert loaded["b.bias"].dtype == torch.float32

    ref_a_f64 = sum((t.to(torch.float64) for t in bf16_list), torch.tensor(0.0, dtype=torch.float64)) / 10.0
    ref_a_u16 = _rne_f64_to_bf16_u16(ref_a_f64.numpy())
    ref_b = (sum((t.to(torch.float64) for t in f32_list), torch.tensor(0.0, dtype=torch.float64)) / 10.0).to(torch.float32)
    assert np.array_equal(loaded["a.weight"].view(torch.uint16).numpy(), ref_a_u16)
    assert torch.equal(loaded["b.bias"].view(torch.uint32), ref_b.view(torch.uint32))


def test_average_steps_ten_step_zero_sum_bf16_bit_exact(tmp_path: Path) -> None:
    """Regression: 10-step uniform averaging must defer division to finalization to avoid 0.1_f64 zero-sum drift."""
    series_dir = tmp_path / "avg_zero_sum"
    store = SeriesStore.create(series_dir, segment_steps=16, view=ViewConfig(enabled=False))

    g = torch.Generator().manual_seed(1234)
    tensors: list[torch.Tensor] = []
    for step in range(10):
        # Mix random bf16 (which naturally hits zero-sum combinations) and explicit canceling pairs
        t = torch.randn((512, 512), generator=g, dtype=torch.bfloat16)
        if step % 2 == 0:
            t[0, :64] = torch.tensor([0.5, -1.25] * 32, dtype=torch.bfloat16)
        else:
            t[0, :64] = torch.tensor([-0.5, 1.25] * 32, dtype=torch.bfloat16)
        tensors.append(t)
        adapters.ingest_torch_checkpoint(store, step, {("w", "master"): t})
    store.flush()

    out_st = tmp_path / "avg10.safetensors"
    store.average_steps(list(range(10)), out_st, tensor_class="master")
    got = load_file(str(out_st))["w"]
    ref_f64 = sum((x.to(torch.float64) for x in tensors), torch.tensor(0.0, dtype=torch.float64)) / 10.0
    ref_u16 = _rne_f64_to_bf16_u16(ref_f64.numpy())
    assert np.array_equal(got.view(torch.uint16).numpy(), ref_u16)


def test_average_steps_weighted_multichunk_dtypes_and_errors(tmp_path: Path) -> None:
    series_dir = tmp_path / "avg_edge"
    store = SeriesStore.create(series_dir, segment_steps=2, view=ViewConfig(enabled=False))

    # > AVG_CHUNK_ELEMS (262_144) so multi-chunk streaming accumulator is exercised
    n_elems = 300_000
    g = torch.Generator().manual_seed(77)
    bf16_steps: list[torch.Tensor] = []
    f32_steps: list[torch.Tensor] = []
    f16_steps: list[torch.Tensor] = []
    f64_steps: list[torch.Tensor] = []
    i32_steps: list[torch.Tensor] = []

    for step in range(3):
        t_f32 = torch.randn(n_elems, generator=g, dtype=torch.float32)
        t_bf16 = t_f32.to(torch.bfloat16)
        t_f16 = t_f32.to(torch.float16)
        t_f64 = (t_f32.to(torch.float64) * (step + 1))
        t_i32 = torch.arange(16, dtype=torch.int32) + step * 100
        bf16_steps.append(t_bf16)
        f32_steps.append(t_f32)
        f16_steps.append(t_f16)
        f64_steps.append(t_f64)
        i32_steps.append(t_i32)
        adapters.ingest_torch_checkpoint(
            store,
            step,
            {
                ("w_bf16", "derived"): t_bf16,
                ("w_f32", "derived"): t_f32,
                ("w_f16", "derived"): t_f16,
                ("w_f64", "derived"): t_f64,
                ("w_i32", "derived"): t_i32,
            },
        )
    # Step 2 stays in WAL (tests mixed segment + WAL averaging)
    assert store.segment_ids == [0]
    assert store.wal_step_ids == [2]

    weights = [0.2, 0.3, 0.5]
    out_w = tmp_path / "weighted.safetensors"
    rep = store.average_steps([0, 1, 2], out_w, weights=weights, tensor_class="derived")
    assert rep.n_steps == 3
    assert rep.n_tensors == 5
    assert rep.output_bytes == out_w.stat().st_size

    loaded = load_file(str(out_w))
    w_sum = sum(weights)
    zero_f64 = torch.tensor(0.0, dtype=torch.float64)
    ref_bf16_f64 = sum((w * t.to(torch.float64) for w, t in zip(weights, bf16_steps, strict=True)), zero_f64) / w_sum
    ref_bf16_u16 = _rne_f64_to_bf16_u16(ref_bf16_f64.numpy())
    ref_f32 = (sum((w * t.to(torch.float64) for w, t in zip(weights, f32_steps, strict=True)), zero_f64) / w_sum).to(torch.float32)
    ref_f16_f64 = sum((w * t.to(torch.float64) for w, t in zip(weights, f16_steps, strict=True)), zero_f64) / w_sum
    ref_f16_u16 = _rne_f64_to_fp16_u16(ref_f16_f64.numpy())
    ref_f64 = sum((w * t for w, t in zip(weights, f64_steps, strict=True)), zero_f64) / w_sum
    assert np.array_equal(loaded["w_bf16"].view(torch.uint16).numpy(), ref_bf16_u16)
    assert torch.allclose(loaded["w_f32"], ref_f32, atol=1e-6, rtol=0)
    assert np.array_equal(loaded["w_f16"].view(torch.uint16).numpy(), ref_f16_u16)
    assert torch.allclose(loaded["w_f64"], ref_f64, atol=1e-12, rtol=0)
    # Non-float integer tensor takes last step
    assert torch.equal(loaded["w_i32"], i32_steps[-1])

    # Validation / error paths
    with pytest.raises(ChronosStateError, match="at least one step_id"):
        store.average_steps([], tmp_path / "e.safetensors")
    with pytest.raises(ChronosStateError, match="weights len 2 != step_ids len 3"):
        store.average_steps([0, 1, 2], tmp_path / "e.safetensors", weights=[0.5, 0.5])
    with pytest.raises(ChronosStateError, match="weights sum must be positive"):
        store.average_steps([0, 1], tmp_path / "e.safetensors", weights=[0.0, 0.0])
    with pytest.raises(ChronosStateError, match="weights sum must be positive"):
        store.average_steps([0, 1], tmp_path / "e.safetensors", weights=[-1.0, 0.5])
    with pytest.raises(ChronosStateError, match="weights must be finite"):
        store.average_steps([0, 1], tmp_path / "e.safetensors", weights=[1.0, float("nan")])
    with pytest.raises(ChronosStateError, match="not found"):
        store.average_steps([0, 999], tmp_path / "e.safetensors")

    # Schema mismatch across steps
    store.ingest_step(3, [TensorInput("w_bf16", np.zeros(4, dtype=np.uint16), tensor_class="derived", dtype="bf16", shape=(4,))])
    with pytest.raises(ChronosStateError, match="schema mismatch"):
        store.average_steps([0, 3], tmp_path / "mismatch.safetensors", tensor_class="derived")


def test_read_tensor_slice_and_prune_steps_edge_cases_and_errors(tmp_path: Path) -> None:
    series_dir = tmp_path / "slice_prune_edge"
    store = SeriesStore.create(series_dir, segment_steps=4, view=ViewConfig(enabled=False))

    f16_0 = np.array([1.0, -2.0, 3.5, 4.25, -5.5, 6.0], dtype="<f2")
    i32_0 = np.array([10, 20, 30, 40, 50, 60], dtype="<i4")
    b_0 = np.array([True, False, True, True, False, False], dtype="|b1")
    store.ingest_step(
        0,
        [
            TensorInput("t_f16", f16_0),
            TensorInput("t_i32", i32_0, tensor_class="buffer"),
            TensorInput("t_bool", b_0, tensor_class="buffer"),
        ],
    )
    store.flush()
    # Step 1 stays in WAL to cover unflushed WAL slicing & mixed WAL+segment pruning
    f16_1 = np.array([2.0, -4.0, 7.0, 8.5, -11.0, 12.0], dtype="<f2")
    store.ingest_step(1, [TensorInput("t_f16", f16_1)])
    store.ingest_step(2, [TensorInput("t_f16", f16_1 + 1.0)])
    assert store.wal_step_ids == [1, 2]

    # Slicing WAL-resident step and multiple dtypes
    assert store.read_tensor_slice(0, "t_f16", 1, 5).raw_bytes() == f16_0[1:5].tobytes()
    assert store.read_tensor_slice(0, "t_i32", 2, 5, tensor_class="buffer").raw_bytes() == i32_0[2:5].tobytes()
    assert store.read_tensor_slice(0, "t_bool", 1, 4, tensor_class="buffer").raw_bytes() == b_0[1:4].tobytes()
    assert store.read_tensor_slice(1, "t_f16", 2, 6).raw_bytes() == f16_1[2:6].tobytes()

    # Slice error paths
    with pytest.raises(ChronosStateError, match="out of bounds"):
        store.read_tensor_slice(0, "t_f16", 4, 2)
    with pytest.raises(ChronosStateError, match="out of bounds"):
        store.read_tensor_slice(0, "t_f16", 0, 7)
    with pytest.raises(OverflowError):
        store.read_tensor_slice(0, "t_f16", -1, 2)
    with pytest.raises(ChronosStateError, match="not found"):
        store.read_tensor_slice(99, "t_f16", 0, 1)
    with pytest.raises(ChronosStateError, match="not found"):
        store.read_tensor_slice(0, "missing", 0, 1)
    with pytest.raises(ValueError, match="unknown tensor_class"):
        store.read_tensor_slice(0, "t_f16", 0, 1, tensor_class="bogus")

    # Prune error paths + no-op + unsorted/duplicate keep + WAL pruning
    with pytest.raises(ChronosStateError, match="at least one step_id"):
        store.prune_steps([])
    with pytest.raises(ChronosStateError, match="does not exist"):
        store.prune_steps([0, 999])

    noop_rep = store.prune_steps([2, 0, 1, 0])  # flushes WAL then keeps all 3 steps
    assert noop_rep.kept_steps == 3 and noop_rep.removed_steps == 0

    prune_rep = store.prune_steps([2, 0, 2])
    assert prune_rep.kept_steps == 2 and prune_rep.removed_steps == 1
    assert store.step_ids == [0, 2]
    assert store.read_tensor_slice(2, "t_f16", 0, 6).raw_bytes() == (f16_1 + 1.0).tobytes()


def test_average_steps_no_double_rounding_witnesses(tmp_path: Path) -> None:
    """Verify strict IEEE-754 RNE directly from f64 avoids f32 double-rounding for both bf16 and fp16."""
    series_dir = tmp_path / "avg_no_double_round"
    store = SeriesStore.create(series_dir, segment_steps=4, view=ViewConfig(enabled=False))

    # bf16 midpoint between 0x3F81 (1 + 2^-7) and 0x3F82 (1 + 2^-6) is 1 + 2^-7 + 2^-8.
    # Weighted avg with [2^19 - 1, 2^19 + 1] / 2^20 = 1 + 2^-7 + 2^-8 - 2^-27:
    # f64 -> f32 -> bf16 double-rounds to 0x3F82, whereas direct f64 -> bf16 yields 0x3F81.
    w_bf16 = [float(2**19 - 1), float(2**19 + 1)]
    bf16_0 = torch.tensor([1.0 + 2**-6], dtype=torch.bfloat16)  # 0x3F82
    bf16_1 = torch.tensor([1.0 + 2**-7], dtype=torch.bfloat16)  # 0x3F81

    # fp16 midpoint between 0x3C01 (1 + 2^-10) and 0x3C02 (1 + 2^-9) is 1 + 2^-10 + 2^-11.
    # Weighted avg with [2^15 - 1, 2^15 + 1] / 2^16 = 1 + 2^-10 + 2^-11 - 2^-26:
    # f64 -> f32 -> fp16 double-rounds to 0x3C02, whereas direct f64 -> fp16 yields 0x3C01.
    w_fp16 = [float(2**15 - 1), float(2**15 + 1)]
    fp16_0 = torch.tensor([1.0 + 2**-9], dtype=torch.float16)   # 0x3C02
    fp16_1 = torch.tensor([1.0 + 2**-10], dtype=torch.float16)  # 0x3C01

    adapters.ingest_torch_checkpoint(
        store,
        0,
        {("bf", "derived"): bf16_0, ("fp", "derived"): fp16_0},
    )
    adapters.ingest_torch_checkpoint(
        store,
        1,
        {("bf", "derived"): bf16_1, ("fp", "derived"): fp16_1},
    )
    store.flush()

    out_bf = tmp_path / "witness_bf16.safetensors"
    store.average_steps([0, 1], out_bf, weights=w_bf16, tensor_class="derived")
    got_bf = load_file(str(out_bf))["bf"].view(torch.uint16).item()
    assert got_bf == 0x3F81

    out_fp = tmp_path / "witness_fp16.safetensors"
    store.average_steps([0, 1], out_fp, weights=w_fp16, tensor_class="derived")
    got_fp = load_file(str(out_fp))["fp"].view(torch.uint16).item()
    assert got_fp == 0x3C01
