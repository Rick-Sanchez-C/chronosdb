"""End-to-end Python tests for Wire v3, Huffman planes, delta batches, O(1) auto-prune,
Skip-Tree chain optimization, offline series ingestion, and distributed step intersection.
"""

from __future__ import annotations

import dataclasses
import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from chronosdb import (
    ChronosConfigWarning,
    ChronosFormatError,
    ChronosStateError,
    OptimizeReport,
    SeriesStore,
    TensorInput,
    ViewConfig,
)
from chronosdb.integrations._distributed import (
    STEP_META_FILENAME,
    atomic_write_json,
    list_committed_steps,
    rank_store_dir,
    resolve_step_id,
    step_dir,
)
from chronosdb.integrations.dcp import DCP_METADATA_FILENAME, list_dcp_steps
from chronosdb.io_safetensors import export_step_to_safetensors, write_safetensors_raw


def _crc32c_fallback_check(manifest_bytes: bytes) -> None:
    # Sanity-check manifest magic
    assert manifest_bytes[:4] == b"CKMF"


def test_wire_v3_header_and_rejects_non_v3_version(tmp_path: Path) -> None:
    store_dir = tmp_path / "wire_v3_check"
    with SeriesStore.create(store_dir) as store:
        arr = np.linspace(-1.0, 1.0, 2048, dtype="<f4")
        store.ingest_step(1, {"w": arr})
        store.flush()

    manifest_path = store_dir / "manifest.bin"
    raw = bytearray(manifest_path.read_bytes())
    _crc32c_fallback_check(bytes(raw))
    version = struct.unpack_from("<H", raw, 4)[0]
    assert version == 3

    # Downgrade version field from 3 -> 2 (before CRC check triggers or with unsupported version)
    struct.pack_into("<H", raw, 4, 2)
    manifest_path.write_bytes(bytes(raw))
    with pytest.raises(ChronosFormatError, match="unsupported format version: 2"):
        SeriesStore.open(store_dir)


def test_huffman_plane_codec_bit_exact_bf16_and_f32_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    store_dir = tmp_path / "huffman_roundtrip"
    # Skewed normal weights produce heavily concentrated IEEE-754 exponent planes (< 409-byte entropy)
    # that trigger PlaneCodec::Huffman = 4 on Rotl1BytePlanes and sparse delta BytePlanes.
    n_elems = 131_072
    w_f32_0 = rng.normal(0.0, 0.02, size=n_elems).astype("<f4")
    t_bf16_0 = torch.from_numpy(w_f32_0).to(torch.bfloat16)
    v_f32_0 = np.abs(rng.normal(1e-4, 2e-5, size=n_elems)).astype("<f4")

    expected: dict[int, tuple[bytes, bytes, bytes]] = {}
    with SeriesStore.create(store_dir, segment_steps=4) as store:
        for step in range(4):
            w_t = (w_f32_0 + rng.normal(0.0, 1e-4, size=n_elems)).astype("<f4")
            b_t = (t_bf16_0.float() + float(step) * 1e-3).to(torch.bfloat16)
            v_t = np.abs(v_f32_0 + rng.normal(0.0, 1e-6, size=n_elems)).astype("<f4")
            b_u16 = b_t.view(torch.uint16).numpy()
            expected[step] = (w_t.tobytes(), b_u16.tobytes(), v_t.tobytes())
            store.ingest_step(
                step,
                [
                    TensorInput("w_master", w_t, tensor_class="master"),
                    TensorInput(
                        "only_bf16",
                        b_u16,
                        tensor_class="master",
                        dtype="bf16",
                        shape=(n_elems,),
                    ),
                    TensorInput("w_master", v_t, tensor_class="v"),
                ],
            )
        store.flush()
        ver = store.verify()
        assert ver.n_steps == 4
        for step, (ew, eb, ev) in expected.items():
            sd = store.read_step(step)
            assert sd.get("w_master", "master").raw_bytes() == ew
            assert sd.get("only_bf16", "master").raw_bytes() == eb
            assert sd.get("w_master", "v").raw_bytes() == ev


def test_delta_batch_steps_warning_isolation_and_recovery(tmp_path: Path) -> None:
    warn_dir = tmp_path / "batch_warn"
    with pytest.warns(ChronosConfigWarning, match="delta_batch_steps_too_small"):
        s_warn = SeriesStore.create(warn_dir, delta_batch_steps=2)
    try:
        codes = {d["code"] for d in s_warn.diagnostics()}
        assert "delta_batch_steps_too_small" in codes
    finally:
        s_warn.close()

    # delta_batch_steps = 4 enforces 100% Keyframe barrier at steps 0, 4, 8 and isolates refs per batch
    iso_dir = tmp_path / "batch_isolation"
    rng = np.random.default_rng(7)
    base = rng.normal(0.0, 0.5, size=16_384).astype("<f4")
    with SeriesStore.create(
        iso_dir,
        delta_batch_steps=4,
        segment_steps=16,
        early_batch_reset=False,
    ) as store:
        for step in range(10):
            w = (base + step * 1e-4).astype("<f4")
            v = (np.abs(base) * 1e-2 + step * 1e-6).astype("<f4")
            store.ingest_step(
                step,
                [
                    TensorInput("layer.w", w, tensor_class="master"),
                    TensorInput("layer.w", v, tensor_class="v"),
                ],
            )
            if step == 5:
                pol_mid = store.batch_policy()
                assert pol_mid["delta_batch_steps"] == 4
                assert pol_mid["current_batch_id"] == 1
                assert pol_mid["steps_in_batch"] == 2
                assert pol_mid["batch_anchor_step_id"] == 4

    # Reopen via open_recover with steps 8, 9 still in WAL -> batch_id=2, steps_in_batch=2 preserved!
    recovered, rec_rep = SeriesStore.open_recover(iso_dir)
    try:
        assert rec_rep.recovered_wal_steps == 2
        pol = recovered.batch_policy()
        assert pol["current_batch_id"] == 2
        assert pol["steps_in_batch"] == 2
        assert pol["batch_anchor_step_id"] == 8

        recovered.flush()
        blocks = recovered.inspect_blocks()
        views = recovered.inspect_views()
        for b in blocks:
            sid = b["step_id"]
            batch_anchor = (sid // 4) * 4
            if sid % 4 == 0:
                assert b["pred_mode"] == "none"
                assert b["chain_depth"] == 0
            elif b["pred_mode"] != "none":
                assert b["ref_step_id"] >= batch_anchor
        for vw in views:
            sid = vw["step_id"]
            batch_anchor = (sid // 4) * 4
            if sid % 4 == 0:
                assert vw["is_keyframe"] is True
            elif not vw["is_keyframe"]:
                assert vw["ref_step_id"] >= batch_anchor
    finally:
        recovered.close()


def test_early_batch_reset_on_regime_spike_and_auto_prune_o1(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n_elems = 8192
    w = rng.normal(0.0, 1.0, size=n_elems).astype("<f4")
    v = np.full(n_elems, 1e-4, dtype="<f4")

    # 1. Early batch reset triggers on large upd_ratio jump at step >= 2 in batch
    ebr_dir = tmp_path / "ebr_spike"
    with SeriesStore.create(ebr_dir, delta_batch_steps=8, early_batch_reset=True) as store:
        for step in range(3):
            w = (w + rng.normal(0.0, 1e-4, size=n_elems)).astype("<f4")
            store.ingest_step(
                step,
                [TensorInput("w", w, "master"), TensorInput("w", v, "v")],
            )
        assert store.batch_policy()["current_batch_id"] == 0
        assert store.batch_policy()["force_next_batch_reset"] is False

        # Massive optimizer jump (upd_ratio >> 4 * ema) -> marks force_next_batch_reset = True
        w_spike = (w + rng.normal(0.0, 0.5, size=n_elems)).astype("<f4")
        store.ingest_step(
            3,
            [TensorInput("w", w_spike, "master"), TensorInput("w", v, "v")],
        )
        assert store.batch_policy()["force_next_batch_reset"] is True

        # Next step opens batch 1 early with 100% Keyframe barrier!
        w_after = (w_spike + rng.normal(0.0, 1e-4, size=n_elems)).astype("<f4")
        store.ingest_step(
            4,
            [TensorInput("w", w_after, "master"), TensorInput("w", v, "v")],
        )
        pol = store.batch_policy()
        assert pol["current_batch_id"] == 1
        assert pol["steps_in_batch"] == 1
        assert pol["batch_anchor_step_id"] == 4
        assert pol["force_next_batch_reset"] is False

    # 2. O(1) zero-rebase auto-prune (keep_views=False vs keep_views=True + dynamic policy toggle)
    for keep_views in (False, True):
        ap_dir = tmp_path / f"autoprune_views_{keep_views}"
        with SeriesStore.create(
            ap_dir,
            delta_batch_steps=4,
            segment_steps=4,
            early_batch_reset=False,
            auto_prune_keep_steps=4,
            auto_prune_keep_views=keep_views,
            view=ViewConfig(enabled=True, block_elems=1024),
        ) as store:
            base = rng.normal(0.0, 0.25, size=4096).astype("<f4")
            for step in range(10):
                cur_w = (base + step * 5e-4).astype("<f4")
                cur_v = (np.abs(base) * 1e-2 + step * 1e-6).astype("<f4")
                store.ingest_step(
                    step,
                    [
                        TensorInput("blk.w", cur_w, "master"),
                        TensorInput("blk.w", cur_v, "v"),
                    ],
                    small_records={"step_tag": f"s{step}".encode()},
                )

            # Steps 0..3 (batch 0) must be consolidated to AnalyticsOnly once >= 4 newer Full steps exist;
            # steps 4..7 (batch 1) also prune once steps 8..9 + batch 1's own tail? Wait: newer Full steps
            # strictly after batch 0 is 6 (steps 4..9 >= 4), whereas newer Full steps strictly after batch 1
            # is 2 (steps 8..9 < 4), so batch 0 is AnalyticsOnly and steps 4..9 remain Full!
            assert store.step_ids == [4, 5, 6, 7, 8, 9]
            assert store.analytics_step_ids == list(range(10))

            # O(1) summaries work across ALL 10 steps (including AnalyticsOnly steps 0..3!)
            sums = store.read_summary()
            assert sorted(sums.keys()) == list(range(10))
            assert sums[0]["blk.w"].w_norm > 0.0

            # Exact read on pruned step raises clear analytics-only ChronosStateError
            with pytest.raises(ChronosStateError, match="analytics-only"):
                store.read_step(0)

            if keep_views:
                v0 = store.read_view([0, 5])
                assert 0 in v0 and "blk.w" in v0[0]
                assert v0[0]["blk.w"].shape == (4096,)
            else:
                with pytest.raises(
                    ChronosStateError, match="views were removed during auto-prune"
                ):
                    store.read_view([0])

            # Dynamic configure_batch_policy validation & execution
            with pytest.raises(ValueError, match="cannot specify both"):
                store.configure_batch_policy(
                    auto_prune_keep_steps=2, disable_auto_prune=True
                )
            store.configure_batch_policy(auto_prune_keep_steps=2)
            assert store.step_ids == [8, 9]
            assert store.analytics_step_ids == list(range(10))
            store.configure_batch_policy(disable_auto_prune=True)
            assert store.batch_policy()["auto_prune_keep_steps"] is None
            ver = store.verify()
            assert ver.n_steps == 10


def test_optimize_chains_and_online_resume_after_optimization(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n_elems = 65_536 + 8192  # > 1 chunk (n_chunks = 2, ~294 KiB) to exercise multi-chunk horizontal striping!
    base_w = rng.normal(0.0, 0.3, size=n_elems).astype("<f4")
    base_v = np.abs(rng.normal(1e-3, 2e-4, size=n_elems)).astype("<f4")

    for preset in ("auto_knee", "min_storage", "fast_restore"):
        sdir = tmp_path / f"opt_{preset}"
        expected_w: dict[int, bytes] = {}
        expected_d: dict[int, bytes] = {}
        with SeriesStore.create(
            sdir,
            delta_batch_steps=4,
            segment_steps=4,
            early_batch_reset=False,
            auto_prune_keep_steps=8,
            auto_prune_keep_views=True,
            view=ViewConfig(enabled=True, block_elems=4096),
        ) as store:
            for step in range(13):
                w_arr = (base_w + rng.normal(0.0, 2e-4, size=n_elems) + step * 1e-4).astype("<f4")
                d_u16 = (
                    torch.from_numpy(w_arr)
                    .to(torch.bfloat16)
                    .view(torch.uint16)
                    .numpy()
                )
                v_arr = np.abs(base_v + rng.normal(0.0, 1e-6, size=n_elems)).astype("<f4")
                expected_w[step] = w_arr.tobytes()
                expected_d[step] = d_u16.tobytes()
                store.ingest_step(
                    step,
                    [
                        TensorInput("model.w", w_arr, "master"),
                        TensorInput(
                            "model.w",
                            d_u16,
                            "derived",
                            dtype="bf16",
                            shape=(n_elems,),
                        ),
                        TensorInput("model.w", v_arr, "v"),
                    ],
                    small_records={"meta": f"step-{step}".encode()},
                )

            # Steps 0..3 were auto-pruned to AnalyticsOnly; steps 4..12 (with step 12 in WAL) are Full!
            assert store.step_ids == list(range(4, 13))
            assert store.analytics_step_ids == list(range(13))
            sums_before = store.read_summary()
            views_before = store.read_view()

            rep = store.optimize_chains(
                preset=preset,
                max_epoch_steps=16,
                max_depth=12,
                max_read_amplification=3.0,
                stripe_threshold_bytes=64 * 1024,  # Force 64 KiB striping path too!
                stripe_chunk_bytes=32 * 1024,
                max_open_bucket_fds=4,
            )
            assert isinstance(rep, OptimizeReport)
            assert dataclasses.is_dataclass(rep)
            assert rep.optimized_steps == 9
            assert rep.preserved_analytics_steps == 4
            assert rep.striped_tensors >= 1
            assert rep.peak_open_bucket_fds <= 4
            assert rep.bytes_after > 0

            # Verify bit-exact restoration of all Full steps & preservation of AnalyticsOnly summaries/views
            for sid in range(4, 13):
                sd = store.read_step(sid)
                assert sd.get("model.w", "master").raw_bytes() == expected_w[sid]
                assert sd.get("model.w", "derived").raw_bytes() == expected_d[sid]
                assert sd.small_records["meta"] == f"step-{sid}".encode()

            sums_after = store.read_summary()
            views_after = store.read_view()
            assert sums_after.keys() == sums_before.keys()
            for sid in range(13):
                assert sums_after[sid]["model.w"] == sums_before[sid]["model.w"]
                np.testing.assert_array_equal(
                    views_after[sid]["model.w"], views_before[sid]["model.w"]
                )

            # Resuming online training after optimize_chains must open a fresh batch with 100% Keyframes!
            w_next = (base_w + 0.01).astype("<f4")
            d_next = (
                torch.from_numpy(w_next).to(torch.bfloat16).view(torch.uint16).numpy()
            )
            store.ingest_step(
                13,
                [
                    TensorInput("model.w", w_next, "master"),
                    TensorInput(
                        "model.w", d_next, "derived", dtype="bf16", shape=(n_elems,)
                    ),
                    TensorInput("model.w", base_v, "v"),
                ],
            )
            store.flush()
            step13_blocks = [
                b for b in store.inspect_blocks() if b["step_id"] == 13 and b["tensor_class"] != "derived"
            ]
            assert len(step13_blocks) == 2
            assert all(b["pred_mode"] == "none" and b["chain_depth"] == 0 for b in step13_blocks)
            assert store.verify().n_steps == 14


def test_ingest_offline_series_safetensors_dir_sharded_and_memory_0ulp(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(999)
    n_elems = 65_536 + 4096  # Multi-chunk to test adaptive sampling + horizontal striping
    ckpt_dir = tmp_path / "raw_safetensors_ckpts"
    ckpt_dir.mkdir()

    base = rng.normal(0.0, 0.4, size=n_elems).astype("<f4")
    mem_steps: list[tuple[int, list[TensorInput], dict[str, bytes]]] = []
    for idx, sid in enumerate([10, 20, 30, 40, 50, 60]):
        w = (base + idx * 2e-4 + rng.normal(0.0, 5e-5, size=n_elems)).astype("<f4")
        d_u16 = torch.from_numpy(w).to(torch.bfloat16).view(torch.uint16).numpy()
        m = (rng.normal(0.0, 1e-3, size=n_elems)).astype("<f4")
        v = np.abs(rng.normal(1e-3, 1e-4, size=n_elems)).astype("<f4")
        fp8_raw = rng.integers(0, 256, size=256, dtype=np.uint8)

        t_inputs = [
            TensorInput("attn.qkv", w, "master"),
            TensorInput("attn.qkv", d_u16, "derived", dtype="bf16", shape=(n_elems,)),
            TensorInput("attn.qkv", m, "m"),
            TensorInput("attn.qkv", v, "v"),
            TensorInput("fp8_scale_buf", fp8_raw, "buffer"),
        ]
        mem_steps.append((sid, t_inputs, {" origin ": f"step_{sid}".encode()}))

        st_map = {
            "attn.qkv": TensorInput("attn.qkv", w, "master"),
            "derived:attn.qkv": TensorInput(
                "derived:attn.qkv", d_u16, "derived", dtype="bf16", shape=(n_elems,)
            ),
            "m:attn.qkv": TensorInput("m:attn.qkv", m, "m"),
            "v:attn.qkv": TensorInput("v:attn.qkv", v, "v"),
            "buffer:fp8_buf": TensorInput("buffer:fp8_buf", fp8_raw, "u8" if False else "buffer"),
        }
        write_safetensors_raw(
            ckpt_dir / f"ckpt_step_{sid:04d}.safetensors",
            st_map,
            metadata={"step": str(sid)},
            ext_dtypes={"buffer:fp8_buf": "F8_E4M3"},
        )

    # 1. Zero-copy FileRange ingestion directly from directory path WITH forced horizontal striping
    st_store_dir = tmp_path / "offline_from_st_dir"
    st_store, st_rep = SeriesStore.ingest_offline_series(
        st_store_dir,
        ckpt_dir,
        preset="auto_knee",
        stripe_threshold_bytes=128 * 1024,  # n_elems * 4 > 278 KiB -> forces horizontal striping!
        stripe_chunk_bytes=64 * 1024,
        max_open_bucket_fds=3,
        view=ViewConfig(enabled=True, block_elems=8192),
    )
    try:
        assert st_rep.optimized_steps == 6
        assert st_rep.striped_tensors >= 3  # master, m, v all > 128 KiB
        assert st_rep.peak_open_bucket_fds <= 3
        assert st_store.step_ids == [10, 20, 30, 40, 50, 60]
        assert st_store.verify().n_steps == 6

        # Round-trip export step 40 back to .safetensors and verify FP8 extended dtype + weights match!
        exported = export_step_to_safetensors(
            st_store, 40, tmp_path / "reexported_40.safetensors"
        )
        raw_hdr_len = struct.unpack("<Q", exported.read_bytes()[:8])[0]
        hdr = json.loads(exported.read_bytes()[8 : 8 + raw_hdr_len].decode("utf-8"))
        assert hdr["fp8_buf"]["dtype"] == "F8_E4M3"
    finally:
        st_store.close()

    # 2. Compare striped vs unstriped in-memory ingest_offline_series for 0-ULP CKSU & bit-exact CKVW
    s_striped, rep_s = SeriesStore.ingest_offline_series(
        tmp_path / "offline_mem_striped",
        mem_steps,
        stripe_threshold_bytes=128 * 1024,
        stripe_chunk_bytes=64 * 1024,
        max_open_bucket_fds=3,
        view=ViewConfig(enabled=True, block_elems=8192),
    )
    s_unstriped, rep_u = SeriesStore.ingest_offline_series(
        tmp_path / "offline_mem_unstriped",
        mem_steps,
        stripe_threshold_bytes=64 * 1024 * 1024,
        view=ViewConfig(enabled=True, block_elems=8192),
    )
    try:
        assert rep_s.striped_tensors >= 3
        assert rep_u.striped_tensors == 0
        for sid, orig_inputs, orig_smalls in mem_steps:
            sd = s_striped.read_step(sid)
            assert sd.small_records == orig_smalls
            for ti in orig_inputs:
                expected_bytes = (
                    ti.data.tobytes()
                    if isinstance(ti.data, np.ndarray)
                    else bytes(ti.data)
                )
                assert sd.get(ti.name, ti.tensor_class).raw_bytes() == expected_bytes

            # 0-ULP summary equality and bit-exact view equality between striped and unstriped!
            sum_s = s_striped.read_summary([sid])[sid]["attn.qkv"]
            sum_u = s_unstriped.read_summary([sid])[sid]["attn.qkv"]
            assert sum_s == sum_u
            vw_s = s_striped.read_view([sid])[sid]["attn.qkv"]
            vw_u = s_unstriped.read_view([sid])[sid]["attn.qkv"]
            np.testing.assert_array_equal(vw_s, vw_u)
    finally:
        s_striped.close()
        s_unstriped.close()


def test_distributed_rank_step_ids_intersection_under_asymmetric_auto_prune(
    tmp_path: Path,
) -> None:
    dist_root = tmp_path / "dist_asymmetric"
    r0_dir = rank_store_dir(dist_root, 0)
    r1_dir = rank_store_dir(dist_root, 1)
    r0_dir.parent.mkdir(parents=True, exist_ok=True)

    # Rank 0 keeps last 4 steps (batches of 4 -> steps 0..7 pruned, steps 8..11 restorable)
    # Rank 1 keeps last 8 steps (batches of 4 -> steps 0..3 pruned, steps 4..11 restorable)
    arr = np.ones(256, dtype="<f4")
    with (
        SeriesStore.create(
            r0_dir,
            delta_batch_steps=4,
            segment_steps=4,
            early_batch_reset=False,
            auto_prune_keep_steps=4,
        ) as s0,
        SeriesStore.create(
            r1_dir,
            delta_batch_steps=4,
            segment_steps=4,
            early_batch_reset=False,
            auto_prune_keep_steps=8,
        ) as s1,
    ):
        for sid in range(12):
            s0.ingest_step(sid, {"w": arr * (sid + 1)})
            s1.ingest_step(sid, {"w": arr * (sid + 1)})
            sdir = step_dir(dist_root, sid)
            atomic_write_json(sdir / STEP_META_FILENAME, {"step_id": sid})
            atomic_write_json(sdir / DCP_METADATA_FILENAME, {"step_id": sid})

        assert s0.step_ids == [8, 9, 10, 11]
        assert s1.step_ids == [4, 5, 6, 7, 8, 9, 10, 11]

    # Restorable distributed steps MUST be the intersection [8, 9, 10, 11], while analytics sees [0..11]!
    assert list_committed_steps(dist_root) == [8, 9, 10, 11]
    assert list_committed_steps(dist_root, include_analytics_only=True) == list(range(12))
    assert list_dcp_steps(dist_root) == [8, 9, 10, 11]
    assert list_dcp_steps(dist_root, include_analytics_only=True) == list(range(12))
    assert resolve_step_id(dist_root, "latest") == 11
    assert resolve_step_id(dist_root, 8) == 8
    with pytest.raises(ChronosStateError, match="AnalyticsOnly"):
        resolve_step_id(dist_root, 5)


def test_open_batch_policy_overrides_and_offline_sharded_hf_subdirs(
    tmp_path: Path,
) -> None:
    # 1. Test open() and open_recover() batch-policy override kwargs
    s_dir = tmp_path / "open_overrides"
    arr = np.linspace(0.0, 1.0, 1024, dtype="<f4")
    with SeriesStore.create(s_dir, delta_batch_steps=4, segment_steps=4) as store:
        for sid in range(9):
            store.ingest_step(sid, {"w": arr + sid * 1e-3})
        assert store.step_ids == list(range(9))

    with pytest.raises(ValueError, match="cannot specify both"):
        SeriesStore.open(s_dir, auto_prune_keep_steps=4, disable_auto_prune=True)

    with SeriesStore.open(
        s_dir,
        early_batch_reset=False,
        auto_prune_keep_steps=4,
        auto_prune_keep_views=True,
    ) as reopened:
        pol = reopened.batch_policy()
        assert pol["early_batch_reset"] is False
        assert pol["auto_prune_keep_steps"] == 4
        assert pol["auto_prune_keep_views"] is True
        # Batch 0 (0..3) pruned immediately on open because steps 4..8 (5 steps >= 4) are newer!
        assert reopened.step_ids == [4, 5, 6, 7, 8]
        assert reopened.analytics_step_ids == list(range(9))

    recovered, _ = SeriesStore.open_recover(s_dir, disable_auto_prune=True)
    try:
        assert recovered.batch_policy()["auto_prune_keep_steps"] is None
    finally:
        recovered.close()

    # 2. Test ingest_offline_series discovering sharded HF subdirectories WITH model dots in directory names!
    hf_root = tmp_path / "hf_sharded_series"
    hf_root.mkdir()
    for sid in (100, 200, 300):
        cdir = hf_root / f"qwen2.5-3b-checkpoint-{sid}"
        cdir.mkdir()
        t_a = (arr + sid * 1e-4).astype("<f4")
        t_b = (arr * 2.0 + sid * 1e-4).astype("<f4")
        write_safetensors_raw(
            cdir / "model-00001-of-00002.safetensors",
            {"layer0.weight": TensorInput("layer0.weight", t_a)},
            metadata={"format": "pt"},
        )
        write_safetensors_raw(
            cdir / "model-00002-of-00002.safetensors",
            {"layer1.weight": TensorInput("layer1.weight", t_b)},
            metadata={"format": "pt"},
        )
        (cdir / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {"total_size": int(t_a.nbytes + t_b.nbytes)},
                    "weight_map": {
                        "layer0.weight": "model-00001-of-00002.safetensors",
                        "layer1.weight": "model-00002-of-00002.safetensors",
                    },
                }
            ),
            encoding="utf-8",
        )
        (cdir / "config.json").write_text(
            json.dumps({"step": sid, "hidden_size": 1024}), encoding="utf-8"
        )

    out_hf = tmp_path / "offline_hf_sharded_store"
    hf_store, hf_rep = SeriesStore.ingest_offline_series(
        out_hf,
        hf_root,
        preset="fast_restore",
    )
    try:
        assert hf_rep.optimized_steps == 3
        assert hf_store.step_ids == [100, 200, 300]
        sd200 = hf_store.read_step(200)
        np.testing.assert_array_equal(
            sd200.get("layer0.weight").array, (arr + 200 * 1e-4).astype("<f4")
        )
        np.testing.assert_array_equal(
            sd200.get("layer1.weight").array, (arr * 2.0 + 200 * 1e-4).astype("<f4")
        )
        assert b"hidden_size" in sd200.small_records["__hf_file__:config.json"]
        assert "__hf_safetensors_metadata__" in sd200.small_records
        assert hf_store.verify().n_steps == 3
    finally:
        hf_store.close()

    # 3. Duplicate tensor key across shards in a directory must raise ValueError upfront
    dup_dir = tmp_path / "dup_shards"
    dup_dir.mkdir()
    write_safetensors_raw(dup_dir / "s1.safetensors", {"w": TensorInput("w", arr)})
    write_safetensors_raw(dup_dir / "s2.safetensors", {"w": TensorInput("w", arr)})
    with pytest.raises(ValueError, match="duplicate tensor"):
        SeriesStore.ingest_offline_series(tmp_path / "dup_out", [(1, dup_dir)])

    # 4. Invalid config in ingest_offline_series must fail upfront WITHOUT leaving a committed manifest
    bad_cfg_dir = tmp_path / "bad_cfg_offline"
    with pytest.raises(ChronosStateError, match="async_staging_min_avail_pct"):
        SeriesStore.ingest_offline_series(
            bad_cfg_dir,
            [(1, {"w": arr}), (2, {"w": arr + 1.0})],
            async_staging_min_avail_pct=99,
        )
    assert not (bad_cfg_dir / "manifest.bin").exists()
    with pytest.raises(ChronosStateError, match="max_chain_depth"):
        SeriesStore.ingest_offline_series(
            bad_cfg_dir,
            [(1, {"w": arr}), (2, {"w": arr + 1.0})],
            max_chain_depth=0,
        )
    assert not (bad_cfg_dir / "manifest.bin").exists()


def test_distributed_summary_asymmetric_autoprune_and_crash_open_recover(
    tmp_path: Path,
) -> None:
    from chronosdb import ChronosCorruptionError
    from chronosdb.integrations.fsdp2 import read_distributed_summary

    dist_root = tmp_path / "dist_sum_and_recover"
    r0_dir = rank_store_dir(dist_root, 0)
    r1_dir = rank_store_dir(dist_root, 1)
    r0_dir.parent.mkdir(parents=True, exist_ok=True)

    w0_base = np.full(256, 3.0, dtype="<f4")  # norm = 3 * 16 = 48
    w1_base = np.full(256, 4.0, dtype="<f4")  # norm = 4 * 16 = 64 -> global hypot = 80
    with (
        SeriesStore.create(
            r0_dir,
            delta_batch_steps=4,
            segment_steps=4,
            early_batch_reset=False,
            auto_prune_keep_steps=4,
        ) as s0,
        SeriesStore.create(
            r1_dir,
            delta_batch_steps=4,
            segment_steps=4,
            early_batch_reset=False,
            auto_prune_keep_steps=8,
        ) as s1,
    ):
        for sid in range(10):
            s0.ingest_step(sid, {"layer.weight": w0_base})
            s1.ingest_step(sid, {"layer.weight": w1_base})
            sdir = step_dir(dist_root, sid)
            atomic_write_json(sdir / STEP_META_FILENAME, {"step_id": sid, "world_size": 2})
            atomic_write_json(sdir / DCP_METADATA_FILENAME, {"step_id": sid})

        # Rank 0 auto-pruned steps 0..3 to AnalyticsOnly; Rank 1 auto-pruned nothing yet or 0..3?
        # Wait: 10 steps -> batches (0..3), (4..7), (8..9). Newer after batch 0 is 6 (steps 4..9).
        # Rank 0 (keep 4): batch 0 pruned (step_ids = 4..9). Rank 1 (keep 8): 6 < 8 so step_ids = 0..9!
        assert s0.step_ids == [4, 5, 6, 7, 8, 9]
        assert s1.step_ids == list(range(10))

    # 1. read_distributed_summary MUST aggregate BOTH shards (num_shards == 2, w_norm == 80.0)
    # even on step 2 where Rank 0 is AnalyticsOnly and Rank 1 is Full!
    dsums = read_distributed_summary(dist_root)
    assert sorted(dsums.keys()) == list(range(10))
    assert dsums[2]["layer.weight"].num_shards == 2
    assert pytest.approx(dsums[2]["layer.weight"].w_norm, rel=1e-6) == 80.0

    # 2. Simulate SIGKILL crash on Rank 1: append partial garbage tail to wal.log AND move manifest.bin -> manifest.bin.prev on Rank 0!
    (r0_dir / "manifest.bin").replace(r0_dir / "manifest.bin.prev")
    with (r1_dir / "wal.log").open("ab") as wf:
        wf.write(b"CKCM\x03\x00truncated_tail")

    # Strict open_recover=False fails on corrupted WAL / missing manifest.bin:
    with pytest.raises((FileNotFoundError, ChronosCorruptionError)):
        resolve_step_id(dist_root, "latest", marker_filename=DCP_METADATA_FILENAME)

    # open_recover=True recovers both ranks cleanly and resolves latest restorable step (9)!
    assert (
        resolve_step_id(
            dist_root,
            "latest",
            marker_filename=DCP_METADATA_FILENAME,
            open_recover=True,
        )
        == 9
    )
    dsums_rec = read_distributed_summary(dist_root, step_ids=[2, 9], open_recover=True)
    assert dsums_rec[2]["layer.weight"].num_shards == 2
    assert dsums_rec[9]["layer.weight"].num_shards == 2
