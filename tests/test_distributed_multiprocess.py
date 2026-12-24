"""Real multi-process distributed tests (`torch.multiprocessing.spawn` + `gloo`) for DCP, FSDP2, and Megatron."""

from __future__ import annotations

import gc
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors import safe_open
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor

from chronosdb import SeriesStore, ViewConfig, adapters
from chronosdb.integrations._distributed import GLOBAL_RANK_STORE_CACHE, rank_store_dir
from chronosdb.integrations.dcp import async_save_dcp, list_dcp_steps, load_dcp, save_dcp
from chronosdb.integrations.fsdp2 import (
    ChronosFSDP2Checkpointer,
    average_distributed_steps,
    consolidate_to_safetensors,
    read_distributed_summary,
)
from chronosdb.integrations.megatron import (
    ChronosLoadShardedStrategy,
    ChronosSaveShardedStrategy,
    consolidate_megatron_step_to_safetensors,
    list_megatron_steps,
)


@dataclass
class _MpShardedTensor:
    key: str
    data: torch.Tensor
    global_shape: tuple[int, ...]
    global_offset: tuple[int, ...]
    replica_id: int | tuple[int, ...] = 0
    flattened_range: Any = None


def _init_gloo(rank: int, world_size: int, init_file: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )


def _dcp_save_worker(rank: int, world_size: int, init_file: str, root: str) -> None:
    _init_gloo(rank, world_size, init_file)
    m: Any = None
    mesh: Any = None
    try:
        # Each rank owns its slice of a 2x8 tensor via FSDP2/DTensor or local tensor keys
        mesh = init_device_mesh("cpu", (world_size,))
        m = torch.nn.Linear(8, 4, bias=False)
        with torch.no_grad():
            m.weight.copy_(torch.arange(32, dtype=torch.float32).reshape(4, 8))
        fully_shard(m, mesh=mesh, mp_policy=MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32))
        save_dcp({"w": m.weight}, root, step_id=1, store_kwargs={"view": ViewConfig(enabled=False)})
        dist.barrier()
    finally:
        del m, mesh
        gc.collect()
        GLOBAL_RANK_STORE_CACHE.close_root(root)
        dist.destroy_process_group()


def _dcp_load_4rank_worker(rank: int, world_size: int, init_file: str, root: str) -> None:
    _init_gloo(rank, world_size, init_file)
    m: Any = None
    mesh: Any = None
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        m = torch.nn.Linear(8, 4, bias=False)
        with torch.no_grad():
            m.weight.zero_()
        fully_shard(m, mesh=mesh, mp_policy=MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32))
        load_dcp({"w": m.weight}, root, step_id=1)
        expected = torch.arange(32, dtype=torch.float32).reshape(4, 8)
        assert isinstance(m.weight, DTensor)
        # Rank `rank` holds row `rank` of the 4x8 weight matrix
        assert torch.equal(m.weight.to_local(), expected[rank : rank + 1])
        dist.barrier()
    finally:
        del m, mesh
        gc.collect()
        GLOBAL_RANK_STORE_CACHE.close_root(root)
        dist.destroy_process_group()


def _fsdp2_worker(rank: int, world_size: int, init_file: str, root: str) -> None:
    _init_gloo(rank, world_size, init_file)
    ckpt_pg = dist.new_group(backend="gloo")
    m: Any = None
    opt: Any = None
    mesh: Any = None
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        torch.manual_seed(77)
        m = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU(), torch.nn.Linear(8, 4))
        mp_pol = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32)
        fully_shard(m[0], mesh=mesh, mp_policy=mp_pol)
        fully_shard(m[2], mesh=mesh, mp_policy=mp_pol)
        fully_shard(m, mesh=mesh, mp_policy=mp_pol)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2)

        with ChronosFSDP2Checkpointer(
            root, store_kwargs={"segment_steps": 4, "view": ViewConfig(enabled=False)}
        ) as ckpt:
            for sid in (10, 20):
                x = torch.randn(2, 8)
                m(x).sum().backward()
                opt.step()
                opt.zero_grad()
                ckpt.save(
                    sid,
                    m,
                    opt,
                    extra_state={"step_tag": sid},
                    save_rng=True,
                    async_save=(sid == 10),
                    process_group=ckpt_pg,
                )
            ckpt.wait()
            dist.barrier()

            saved_locals = [cast(DTensor, p).to_local().clone() for p in m.parameters()]
            rng_sample = torch.rand(4)

            with torch.no_grad():
                for p in m.parameters():
                    p.zero_()

            # Load WITHOUT passing extra_state={} -> must still restore extra_state + RNG!
            restored_extra = ckpt.load(
                m,
                opt,
                step_id=20,
                restore_rng=True,
                process_group=ckpt_pg,
            )
            assert restored_extra == {"step_tag": 20}
            for p, exp_l in zip(m.parameters(), saved_locals, strict=True):
                assert torch.equal(cast(DTensor, p).to_local(), exp_l)
            assert torch.equal(torch.rand(4), rng_sample)
            dist.barrier()
    finally:
        del m, opt, mesh
        gc.collect()
        GLOBAL_RANK_STORE_CACHE.close_root(root)
        dist.destroy_process_group(ckpt_pg)
        dist.destroy_process_group()


def _megatron_worker(rank: int, world_size: int, init_file: str, root: str) -> None:
    _init_gloo(rank, world_size, init_file)
    try:
        full_w = torch.arange(32, dtype=torch.float32).reshape(4, 8)
        full_buf = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
        local_w = full_w[rank * 2 : (rank + 1) * 2, :].clone()
        sd: dict[str, Any] = {
            "model": {
                "proj.weight": _MpShardedTensor(
                    key="model.proj.weight",
                    data=local_w,
                    global_shape=(4, 8),
                    global_offset=(rank * 2, 0),
                ),
                "rotary_buf": _MpShardedTensor(
                    key="model.rotary_buf",
                    data=full_buf.clone(),
                    global_shape=(4,),
                    global_offset=(0,),
                    replica_id=0 if rank == 0 else rank,
                ),
            },
            "hyper": {"lr": 0.003, "tag": "meg_gloo"},
        }
        fp8_dt = getattr(torch, "float8_e4m3fn", None)
        if fp8_dt is not None and rank == 0:
            sd["model"]["fp8_scale"] = _MpShardedTensor(
                key="model.fp8_scale",
                data=torch.arange(16, dtype=torch.uint8).reshape(4, 4).view(fp8_dt),
                global_shape=(4, 4),
                global_offset=(0, 0),
                replica_id=0,
            )

        strat = ChronosSaveShardedStrategy(
            root,
            step_id=5,
            store_kwargs={"view": ViewConfig(enabled=False)},
        )
        req = strat.async_save(sd, Path(root) / "iter_0000005")
        req.execute_sync()
        dist.barrier()

        # Verify load restores both sharded tensors and plain_items
        dst_sd: dict[str, Any] = {
            "model": {
                "proj.weight": _MpShardedTensor(
                    key="model.proj.weight",
                    data=torch.empty(4, 4, dtype=torch.float32),
                    global_shape=(4, 8),
                    global_offset=(0, rank * 4),
                ),
                "rotary_buf": _MpShardedTensor(
                    key="model.rotary_buf",
                    data=torch.empty(4, dtype=torch.float32),
                    global_shape=(4,),
                    global_offset=(0,),
                ),
            },
            "hyper": {"lr": 0.0, "tag": ""},
        }
        loader = ChronosLoadShardedStrategy(root, step_id=5)
        loader.load(dst_sd, Path(root) / "iter_0000005")
        assert torch.equal(dst_sd["model"]["proj.weight"].data, full_w[:, rank * 4 : (rank + 1) * 4])
        assert torch.equal(dst_sd["model"]["rotary_buf"].data, full_buf)
        assert dst_sd["hyper"] == {"lr": 0.003, "tag": "meg_gloo"}
        dist.barrier()
    finally:
        gc.collect()
        GLOBAL_RANK_STORE_CACHE.close_root(root)
        dist.destroy_process_group()


def test_multiprocess_dcp_2_to_4_resharding_and_crash_overwrite(tmp_path: Path) -> None:
    init_file = str(tmp_path / "pg_dcp")
    root = tmp_path / "dcp_mp"
    mp.spawn(_dcp_save_worker, args=(2, init_file, str(root)), nprocs=2, join=True)  # type: ignore[attr-defined]
    assert list_dcp_steps(root) == [1]

    init_file_4 = str(tmp_path / "pg_dcp4")
    mp.spawn(_dcp_load_4rank_worker, args=(4, init_file_4, str(root)), nprocs=4, join=True)  # type: ignore[attr-defined]

    # Single-process crash/rollback on same step_id: uncommitted step 2, then re-save step 2
    crash_root = tmp_path / "dcp_crash_same_step"
    try:
        save_dcp({"w": torch.ones(4, 4)}, crash_root, step_id=1, no_dist=True)
        GLOBAL_RANK_STORE_CACHE.close_root(crash_root)

        r0 = SeriesStore.open(rank_store_dir(crash_root, 0))
        adapters.ingest_torch_checkpoint(r0, 2, {"w": torch.full((4, 4), 99.0)})
        r0.close()

        # Now real save_dcp at step_id=2 must prune uncommitted orphan step 2 and succeed
        save_dcp({"w": torch.full((4, 4), 7.0)}, crash_root, step_id=2, no_dist=True)
        out = {"w": torch.empty(4, 4)}
        load_dcp(out, crash_root, step_id=2, no_dist=True)
        assert torch.equal(out["w"], torch.full((4, 4), 7.0))

        # Also test crash on very first step (step 1 uncommitted -> reset cleanly)
        first_crash = tmp_path / "dcp_crash_first"
        save_dcp({"w": torch.ones(4, 4)}, first_crash, step_id=1, no_dist=True)
        GLOBAL_RANK_STORE_CACHE.close_root(first_crash)
        # Remove step_000000001/.metadata to simulate crash before commit
        shutil.rmtree(first_crash / "steps" / "step_000000001")
        save_dcp({"w": torch.full((4, 4), 3.0)}, first_crash, step_id=1, no_dist=True)
        out2 = {"w": torch.empty(4, 4)}
        load_dcp(out2, first_crash, step_id=1, no_dist=True)
        assert torch.equal(out2["w"], torch.full((4, 4), 3.0))
        _ = async_save_dcp
    finally:
        GLOBAL_RANK_STORE_CACHE.close_root(crash_root)
        GLOBAL_RANK_STORE_CACHE.close_root(tmp_path / "dcp_crash_first")


def test_multiprocess_fsdp2_save_load_summary_and_streaming_consolidate(tmp_path: Path) -> None:
    init_file = str(tmp_path / "pg_fsdp2")
    root = tmp_path / "fsdp2_mp"
    mp.spawn(_fsdp2_worker, args=(2, init_file, str(root)), nprocs=2, join=True)  # type: ignore[attr-defined]

    sums = read_distributed_summary(root, step_ids=[10, 20])
    assert 20 in sums and len(sums[20]) > 0
    consolidate_path = consolidate_to_safetensors(root, 20, tmp_path / "fsdp2_out", max_shard_size="128B")
    assert consolidate_path.name == "model.safetensors.index.json"
    avg_path = average_distributed_steps(root, [10, 20], tmp_path / "fsdp2_avg", max_shard_size="128B")
    assert avg_path.name == "model.safetensors.index.json"


def test_multiprocess_megatron_and_edge_validations(tmp_path: Path) -> None:
    init_file = str(tmp_path / "pg_meg")
    root = tmp_path / "meg_mp"
    mp.spawn(_megatron_worker, args=(2, init_file, str(root)), nprocs=2, join=True)  # type: ignore[attr-defined]
    assert list_megatron_steps(root) == [5]

    out_st = consolidate_megatron_step_to_safetensors(root, 5, tmp_path / "meg_out")
    with safe_open(str(out_st), framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        assert "model.proj.weight" in keys
        assert "model.rotary_buf" in keys
        fp8_dt = getattr(torch, "float8_e4m3fn", None)
        if fp8_dt is not None:
            assert sf.get_tensor("model.fp8_scale").dtype == fp8_dt

    # Verify flattened_range raises NotImplementedError and missing shard gap raises ValueError
    strat = ChronosSaveShardedStrategy(root, step_id=6, rank=0, world_size=1)
    with pytest.raises(NotImplementedError, match="flattened_range"):
        strat.save(
            {
                "x": _MpShardedTensor(
                    key="x",
                    data=torch.ones(4),
                    global_shape=(4,),
                    global_offset=(0,),
                    flattened_range=slice(0, 4),
                )
            },
            tmp_path / "iter_6",
        )

    loader = ChronosLoadShardedStrategy(root, step_id=5)
    with pytest.raises(ValueError, match="incomplete shard coverage"):
        loader.load(
            {
                "proj": _MpShardedTensor(
                    key="model.proj.weight",
                    data=torch.empty(4, 10, dtype=torch.float32),
                    global_shape=(4, 10),
                    global_offset=(0, 0),
                )
            },
            tmp_path / "iter_5",
        )
