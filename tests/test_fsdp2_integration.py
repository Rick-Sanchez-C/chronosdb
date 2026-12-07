"""Phase 2 tests: PyTorch FSDP2 (`fully_shard` + `DTensor`), distributed CKSU telemetry, and offline consolidation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.distributed as dist
from safetensors import safe_open
from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
from torch.distributed.checkpoint.metadata import (
    STORAGE_TYPES,
    ChunkStorageMetadata,
    Metadata,
    MetadataIndex,
    TensorProperties,
    TensorStorageMetadata,
)
from torch.distributed.checkpoint.planner import (
    SavePlan,
    TensorWriteData,
    WriteItem,
    WriteItemType,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from torch.testing._internal.distributed.fake_pg import FakeStore

from chronosdb import ViewConfig
from chronosdb.integrations._distributed import GLOBAL_RANK_STORE_CACHE
from chronosdb.integrations.dcp import ChronosStorageWriter
from chronosdb.integrations.fsdp2 import (
    ChronosFSDP2Checkpointer,
    ChronosFSDP2State,
    average_distributed_steps,
    consolidate_to_safetensors,
    read_distributed_summary,
)


def test_fsdp2_fully_shard_dtensor_save_and_resume_with_fake_pg(tmp_path: Path) -> None:
    root = tmp_path / "fsdp2_fake_pg"
    if dist.is_initialized():
        dist.destroy_process_group()
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        torch.manual_seed(42)

        def build_model() -> torch.nn.Sequential:
            m = torch.nn.Sequential(
                torch.nn.Linear(16, 16),
                torch.nn.ReLU(),
                torch.nn.Linear(16, 8),
            )
            mp = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32)
            fully_shard(m[0], mesh=mesh, mp_policy=mp)
            fully_shard(m[2], mesh=mesh, mp_policy=mp)
            fully_shard(m, mesh=mesh, mp_policy=mp)
            return m

        model = build_model()
        assert all(isinstance(p, DTensor) for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

        with ChronosFSDP2Checkpointer(
            root,
            store_kwargs={"segment_steps": 8, "view": ViewConfig(enabled=False)},
            pinned_pool_bytes=2 * 1024 * 1024,
        ) as ckpt:
            for step in range(1, 4):
                x = torch.randn(4, 16)
                loss = model(x).sum()
                loss.backward()
                opt.step()
                opt.zero_grad()

                extra = {"epoch": step, "lr": 1e-2 / step}
                ckpt.save(step, model, opt, extra_state=extra, async_save=(step < 3))

            ckpt.wait()
            assert ckpt.steps() == [1, 2, 3]

            saved_params = [cast(DTensor, p).to_local().clone() for p in model.parameters()]
            saved_state_vals = [
                v.to_local().clone() if isinstance(v, DTensor) else v.clone()
                for p in model.parameters()
                for v in opt.state[p].values()
                if torch.is_tensor(v)
            ]

            # Mutate model and optimizer, then load step 3 back cleanly
            with torch.no_grad():
                for p in model.parameters():
                    p.zero_()
            for p in model.parameters():
                for v in opt.state[p].values():
                    if torch.is_tensor(v):
                        v.zero_()

            restored_extra = ckpt.load(model, opt, step_id="latest", extra_state={})
            assert restored_extra == {"epoch": 3, "lr": 1e-2 / 3}
            for p, exp_local in zip(model.parameters(), saved_params, strict=True):
                assert torch.equal(cast(DTensor, p).to_local(), exp_local)

            # Verify optimizer state tensors restored identically
            restored_state_vals = [
                v.to_local() if isinstance(v, DTensor) else v
                for p in model.parameters()
                for v in opt.state[p].values()
                if torch.is_tensor(v)
            ]
            assert len(restored_state_vals) == len(saved_state_vals)
            for got_v, exp_v in zip(restored_state_vals, saved_state_vals, strict=True):
                assert torch.equal(got_v, exp_v)

        # Test ChronosFSDP2State buffer capture
        buf_mod = torch.nn.BatchNorm1d(8)
        fsdp_state = ChronosFSDP2State(buf_mod)
        assert "running_mean" in fsdp_state.buffer_names()
        assert "model.running_mean" in fsdp_state.buffer_names()
    finally:
        GLOBAL_RANK_STORE_CACHE.close_root(root)
        if dist.is_initialized():
            dist.destroy_process_group()


def _save_simulated_2rank_fsdp_step(
    root: Path,
    step_id: int,
    full_tensors: dict[str, torch.Tensor],
    opt_m: dict[str, torch.Tensor],
    opt_v: dict[str, torch.Tensor],
) -> None:
    writers = {
        r: ChronosStorageWriter(root, step_id=step_id, store_kwargs={"view": ViewConfig(enabled=False)})
        for r in (0, 1)
    }
    for r, w in writers.items():
        w.set_up_storage_writer(is_coordinator=(r == 0), rank=r, use_collectives=True)

    rank_maps: dict[int, dict[str, torch.Tensor]] = {0: {}, 1: {}}
    plans: dict[int, SavePlan] = {}
    sd_meta: dict[str, STORAGE_TYPES] = {}

    for r in (0, 1):
        items: list[WriteItem] = []
        for base_fqn, full_t in full_tensors.items():
            fqn = f"app.model.{base_fqn}"
            rows = full_t.shape[0]
            half = rows // 2
            r_start = 0 if r == 0 else half
            r_len = half if r == 0 else (rows - half)
            shard_t = full_t[r_start : r_start + r_len].clone()
            off = (r_start,) + (0,) * (full_t.ndim - 1)
            rank_maps[r][fqn] = shard_t
            items.append(
                WriteItem(
                    index=MetadataIndex(fqn=fqn, offset=torch.Size(off)),
                    type=WriteItemType.SHARD,
                    tensor_data=TensorWriteData(
                        chunk=ChunkStorageMetadata(torch.Size(off), torch.Size(shard_t.shape)),
                        properties=TensorProperties(dtype=full_t.dtype),
                        size=torch.Size(full_t.shape),
                    ),
                )
            )
            if r == 0:
                sd_meta[fqn] = TensorStorageMetadata(
                    properties=TensorProperties(dtype=full_t.dtype),
                    size=torch.Size(full_t.shape),
                    chunks=[
                        ChunkStorageMetadata(torch.Size(off), torch.Size((half, *full_t.shape[1:]))),
                        ChunkStorageMetadata(
                            torch.Size((half,) + (0,) * (full_t.ndim - 1)),
                            torch.Size((rows - half, *full_t.shape[1:])),
                        ),
                    ],
                )

            # Matching AdamW m / v shards so CKSU aggregates w_norm, m_norm, and v_hist
            for suffix, src_dict in (("exp_avg", opt_m), ("exp_avg_sq", opt_v)):
                opt_fqn = f"app.optim.state.{base_fqn}.{suffix}"
                opt_full = src_dict[base_fqn]
                opt_shard = opt_full[r_start : r_start + r_len].clone()
                rank_maps[r][opt_fqn] = opt_shard
                items.append(
                    WriteItem(
                        index=MetadataIndex(fqn=opt_fqn, offset=torch.Size(off)),
                        type=WriteItemType.SHARD,
                        tensor_data=TensorWriteData(
                            chunk=ChunkStorageMetadata(torch.Size(off), torch.Size(opt_shard.shape)),
                            properties=TensorProperties(dtype=opt_full.dtype),
                            size=torch.Size(opt_full.shape),
                        ),
                    )
                )
                if r == 0:
                    sd_meta[opt_fqn] = TensorStorageMetadata(
                        properties=TensorProperties(dtype=opt_full.dtype),
                        size=torch.Size(opt_full.shape),
                        chunks=[
                            ChunkStorageMetadata(torch.Size(off), torch.Size((half, *opt_full.shape[1:]))),
                            ChunkStorageMetadata(
                                torch.Size((half,) + (0,) * (opt_full.ndim - 1)),
                                torch.Size((rows - half, *opt_full.shape[1:])),
                            ),
                        ],
                    )
        plans[r] = writers[r].prepare_local_plan(SavePlan(items=items))

    g_plans = writers[0].prepare_global_plan([plans[0], plans[1]])

    class _Planner(DefaultSavePlanner):
        def __init__(self, m: dict[str, torch.Tensor]) -> None:
            super().__init__()
            self._m = m

        def resolve_data(self, write_item: WriteItem) -> torch.Tensor:
            return self._m[write_item.index.fqn]

    results = [writers[r].write_data(g_plans[r], _Planner(rank_maps[r])).wait() for r in (0, 1)]
    writers[0].finish(Metadata(state_dict_metadata=sd_meta), results)


def test_fsdp2_distributed_summary_and_offline_consolidate_and_average(tmp_path: Path) -> None:
    assert not dist.is_initialized()
    root = tmp_path / "fsdp2_offline"

    torch.manual_seed(7)
    steps_w: dict[int, dict[str, torch.Tensor]] = {}
    steps_m: dict[int, dict[str, torch.Tensor]] = {}
    steps_v: dict[int, dict[str, torch.Tensor]] = {}

    base_w0 = torch.randn(16, 32, dtype=torch.float32)
    base_w1 = torch.randn(8, 16, dtype=torch.float32)

    try:
        for sid in (10, 20, 30):
            w_map = {
                "layer0.weight": base_w0 + sid * 0.01,
                "layer1.weight": (base_w1 - sid * 0.005).to(torch.bfloat16),
            }
            m_map = {
                "layer0.weight": torch.full((16, 32), sid * 0.02, dtype=torch.float32),
                "layer1.weight": torch.full((8, 16), sid * 0.01, dtype=torch.float32),
            }
            v_map = {
                "layer0.weight": torch.linspace(1e-6, 1e-2 * sid, 16 * 32, dtype=torch.float32).reshape(16, 32),
                "layer1.weight": torch.full((8, 16), 1e-4 * sid, dtype=torch.float32),
            }
            steps_w[sid] = w_map
            steps_m[sid] = m_map
            steps_v[sid] = v_map
            _save_simulated_2rank_fsdp_step(root, sid, w_map, m_map, v_map)

        GLOBAL_RANK_STORE_CACHE.close_root(root)

        # 1. Exact O(1) distributed summary aggregation across 2 shards (no weights decoded)
        dist_sums = read_distributed_summary(root, step_ids=[10, 30])
        assert set(dist_sums.keys()) == {10, 30}
        s30 = dist_sums[30]["layer0.weight"]
        assert s30.num_shards == 2
        exp_w_norm = float(torch.linalg.vector_norm(steps_w[30]["layer0.weight"].to(torch.float64)).item())
        exp_m_norm = float(torch.linalg.vector_norm(steps_m[30]["layer0.weight"].to(torch.float64)).item())
        assert math.isclose(s30.w_norm, exp_w_norm, rel_tol=1e-12)
        assert math.isclose(s30.m_norm, exp_m_norm, rel_tol=1e-12)
        assert int(np.sum(s30.v_hist)) + s30.v_zeros == 16 * 32
        assert s30.nonfinite == 0
        assert math.isfinite(s30.p50) and s30.p99 >= s30.p50 >= s30.p1

        # 2. Offline consolidation (single file & multi-shard) with torch.distributed uninitialized
        out_single = tmp_path / "consolidated_single"
        st_path = consolidate_to_safetensors(root, "latest", out_single)
        assert st_path == out_single / "model.safetensors"
        with safe_open(str(st_path), framework="pt", device="cpu") as sf:
            assert set(sf.keys()) == {"layer0.weight", "layer1.weight"}
            assert torch.equal(sf.get_tensor("layer0.weight"), steps_w[30]["layer0.weight"])
            assert torch.equal(
                sf.get_tensor("layer1.weight").view(torch.uint16),
                steps_w[30]["layer1.weight"].view(torch.uint16),
            )

        out_sharded = tmp_path / "consolidated_sharded"
        idx_path = consolidate_to_safetensors(root, 20, out_sharded, max_shard_size="1KB")
        assert idx_path == out_sharded / "model.safetensors.index.json"
        idx_json: dict[str, Any] = json.loads(idx_path.read_text(encoding="utf-8"))
        assert set(idx_json["weight_map"].keys()) == {"layer0.weight", "layer1.weight"}
        assert len(set(idx_json["weight_map"].values())) == 2

        # 3. Offline streaming f64 RNE weighted averaging across steps [10, 20, 30]
        out_avg = tmp_path / "averaged_out"
        avg_weights = [0.2, 0.3, 0.5]
        avg_file = average_distributed_steps(root, [10, 20, 30], out_avg, weights=avg_weights)
        exp_avg_0 = (
            0.2 * steps_w[10]["layer0.weight"].to(torch.float64)
            + 0.3 * steps_w[20]["layer0.weight"].to(torch.float64)
            + 0.5 * steps_w[30]["layer0.weight"].to(torch.float64)
        ).to(torch.float32)
        exp_avg_1 = (
            0.2 * steps_w[10]["layer1.weight"].to(torch.float64)
            + 0.3 * steps_w[20]["layer1.weight"].to(torch.float64)
            + 0.5 * steps_w[30]["layer1.weight"].to(torch.float64)
        ).to(torch.bfloat16)

        with safe_open(str(avg_file), framework="pt", device="cpu") as sf:
            assert torch.equal(sf.get_tensor("layer0.weight"), exp_avg_0)
            assert torch.equal(
                sf.get_tensor("layer1.weight").view(torch.uint16),
                exp_avg_1.view(torch.uint16),
            )
    finally:
        GLOBAL_RANK_STORE_CACHE.close_root(root)


def test_fsdp2_summary_chunk_grouping_nan_hypot_upd_ref_and_bool_shard_size(tmp_path: Path) -> None:
    import pytest

    from chronosdb import SeriesStore, adapters
    from chronosdb.integrations.dcp import DCP_METADATA_FILENAME
    from chronosdb.integrations.fsdp2 import _parse_shard_size

    with pytest.raises(ValueError, match="max_shard_size"):
        _parse_shard_size(True)  # type: ignore[arg-type]

    root = tmp_path / "fsdp2_summary_edge"
    try:
        # Rank 0 writes step 10 and step 20 (has upd_ref_step=10 at step 20)
        r0 = SeriesStore.create(root / "ranks" / "rank_00000", view=ViewConfig(enabled=False))
        adapters.ingest_torch_checkpoint(
            r0,
            10,
            {
                ("w__chunk0", "master"): torch.full((4, 4), 3.0, dtype=torch.float32),
                ("w_nan", "master"): torch.ones((4, 4), dtype=torch.float32),
            },
        )
        adapters.ingest_torch_checkpoint(
            r0,
            20,
            {
                ("w__chunk0", "master"): torch.full((4, 4), 3.0, dtype=torch.float32),
                ("w_nan", "master"): torch.tensor([float("nan"), 1.0, 2.0, 3.0], dtype=torch.float32),
            },
        )
        r0.close()

        # Rank 1 writes step 20 ONLY (no prior step 10 -> has_upd_ref=False at step 20)
        r1 = SeriesStore.create(root / "ranks" / "rank_00001", view=ViewConfig(enabled=False))
        adapters.ingest_torch_checkpoint(
            r1,
            20,
            {
                ("w__chunk1", "master"): torch.full((4, 4), 4.0, dtype=torch.float32),
                ("w_nan", "master"): torch.ones((4,), dtype=torch.float32),
            },
        )
        r1.close()

        for sid in (10, 20):
            sdir = root / "steps" / f"step_{sid:09d}"
            sdir.mkdir(parents=True, exist_ok=True)
            (sdir / DCP_METADATA_FILENAME).write_bytes(b"ok")

        sums = read_distributed_summary(root, step_ids=[20])
        assert "w" in sums[20]
        # math.hypot avoids 1e320 float64 square overflow -> finite result!
        assert math.isfinite(sums[20]["w"].w_norm)
        # Mismatched upd_ref_step between rank 0 (10) and rank 1 (None) -> has_upd_ref=False
        assert sums[20]["w"].has_upd_ref is False
        assert math.isnan(sums[20]["w"].upd_norm)
        # NaN in shard 0 propagates deterministically
        assert sums[20]["w_nan"].nonfinite >= 1
        assert math.isnan(sums[20]["w_nan"].w_norm)
    finally:
        GLOBAL_RANK_STORE_CACHE.close_root(root)
