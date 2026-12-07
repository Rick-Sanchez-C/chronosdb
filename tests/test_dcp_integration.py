"""Phase 1 tests: PyTorch DCP StorageWriter/StorageReader, async_save, N->M resharding, and crash atomicity."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, cast

import torch
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner, DefaultSavePlanner
from torch.distributed.checkpoint.metadata import (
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
from torch.distributed.checkpoint.planner_helpers import create_read_items_for_chunk_list

from chronosdb import SeriesStore, ViewConfig, adapters
from chronosdb.integrations._distributed import GLOBAL_RANK_STORE_CACHE, rank_store_dir
from chronosdb.integrations.dcp import (
    ChronosStorageReader,
    ChronosStorageWriter,
    async_save_dcp,
    list_dcp_steps,
    load_dcp,
    save_dcp,
)


def test_dcp_multi_step_compression_bf16_derived_and_bytes_io(tmp_path: Path) -> None:
    root = tmp_path / "dcp_series"
    special_u16 = torch.tensor(
        [0x0000, 0x8000, 0x7FC1, 0xFFFF, 0x7F80, 0xFF80, 0x3F80, 0xBF80],
        dtype=torch.uint16,
    )
    special_bf16 = special_u16.view(torch.bfloat16).reshape(2, 4)
    w_master = torch.linspace(-1.0, 1.0, 256, dtype=torch.float32).reshape(16, 16)

    try:
        for step in (0, 10, 20, 30):
            cur_master = w_master + step * 1e-3
            cur_derived = cur_master.to(torch.bfloat16)
            state_dict = {
                "master:layer0.weight": cur_master,
                "derived:layer0.weight": cur_derived,
                "derived:special.bf16": (special_u16 ^ step).view(torch.bfloat16).reshape(2, 4),
                "optim.state.layer0.weight.exp_avg": torch.full((16, 16), step * 0.01, dtype=torch.float32),
                "optim.state.layer0.weight.exp_avg_sq": torch.full((16, 16), 1e-4 + step * 1e-5, dtype=torch.float32),
                "buffer:rotary.inv_freq": torch.arange(16, dtype=torch.float32),
                "meta_bytes": io.BytesIO(f"rng_step_{step}".encode()),
                "step_scalar": step,
            }
            save_dcp(
                state_dict,
                root,
                step_id=step,
                no_dist=True,
                store_kwargs={"segment_steps": 16, "view": ViewConfig(enabled=False)},
            )

        assert list_dcp_steps(root) == [0, 10, 20, 30]

        # Verify temporal delta compression, DERIVED_RNE, and CKSU summaries inside rank_00000 store
        rank0_store = GLOBAL_RANK_STORE_CACHE.get_if_open(root, 0)
        assert rank0_store is not None
        metrics = rank0_store.metrics()
        assert metrics.blocks_sub_prev > 0
        assert metrics.blocks_derived_rne > 0
        sums = rank0_store.read_summary([0, 30])
        assert "layer0.weight" in sums[0] and "layer0.weight" in sums[30]

        # Load latest (step 30) bit-exact
        target: dict[str, Any] = {
            "master:layer0.weight": torch.empty(16, 16, dtype=torch.float32),
            "derived:layer0.weight": torch.empty(16, 16, dtype=torch.bfloat16),
            "derived:special.bf16": torch.empty_like(special_bf16),
            "optim.state.layer0.weight.exp_avg": torch.empty(16, 16, dtype=torch.float32),
            "optim.state.layer0.weight.exp_avg_sq": torch.empty(16, 16, dtype=torch.float32),
            "buffer:rotary.inv_freq": torch.empty(16, dtype=torch.float32),
            "meta_bytes": io.BytesIO(),
            "step_scalar": 0,
        }
        load_dcp(target, root, step_id="latest", no_dist=True)

        exp30_master = w_master + 30 * 1e-3
        assert torch.equal(target["master:layer0.weight"].view(torch.uint32), exp30_master.view(torch.uint32))
        assert torch.equal(
            target["derived:layer0.weight"].view(torch.uint16),
            exp30_master.to(torch.bfloat16).view(torch.uint16),
        )
        assert torch.equal(
            target["derived:special.bf16"].view(torch.uint16),
            (special_u16 ^ 30).reshape(2, 4),
        )
        assert target["meta_bytes"].getvalue() == b"rng_step_30"
        assert target["step_scalar"] == 30

        # Load earlier step (10)
        load_dcp(target, root, step_id=10, no_dist=True)
        assert target["step_scalar"] == 10
        assert target["meta_bytes"].getvalue() == b"rng_step_10"
        assert torch.equal(
            target["derived:special.bf16"].view(torch.uint16),
            (special_u16 ^ 10).reshape(2, 4),
        )
    finally:
        GLOBAL_RANK_STORE_CACHE.close_root(root)


def test_dcp_async_save_with_pinned_pool_and_overwrite_in_place(tmp_path: Path) -> None:
    root = tmp_path / "dcp_async"
    w = torch.arange(1024, dtype=torch.float32).reshape(32, 32)
    snap = w.clone()

    try:
        with adapters.PinnedBufferPool(max_bytes=512 * 1024, pin_memory=False) as pool:
            fut = async_save_dcp(
                {"model.w": w, "step": 5},
                root,
                step_id=5,
                no_dist=True,
                pinned_pool=pool,
            )
            # Overwrite in place while async write runs
            w.fill_(-123.0)
            fut.result()
            assert pool.idle_bytes == pool.allocated_bytes

        loaded = {"model.w": torch.empty_like(snap), "step": 0}
        load_dcp(loaded, root, step_id=5, no_dist=True)
        assert torch.equal(loaded["model.w"], snap)
        assert loaded["step"] == 5
    finally:
        GLOBAL_RANK_STORE_CACHE.close_root(root)


def test_dcp_multi_rank_resharding_2_to_4_and_1(tmp_path: Path) -> None:
    """Exercises full multi-rank DCP protocol in-process: save on 2 ranks -> load on 4 ranks and 1 rank."""
    root = tmp_path / "dcp_reshard"
    full_w = torch.arange(128, dtype=torch.float32).reshape(8, 16)
    full_bf16 = full_w.to(torch.bfloat16)
    # Inject special NaN and -0.0 in bf16 across all 4 quadrants
    u16 = full_bf16.view(torch.uint16).clone()
    u16[1, 3] = 0x8000
    u16[6, 12] = 0x7FC1
    full_bf16 = u16.view(torch.bfloat16)
    repl_bias = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)

    try:
        # --- Save on world_size = 2 (sharded along dim 1: [:, 0:8] on rank 0, [:, 8:16] on rank 1) ---
        rank_tensors = {
            0: {
                "w_master": full_w[:, :8].clone(),
                "w_bf16": full_bf16[:, :8].clone(),
                "bias": repl_bias.clone(),
            },
            1: {
                "w_master": full_w[:, 8:].clone(),
                "w_bf16": full_bf16[:, 8:].clone(),
                # Replicated tensor deduplicated by global plan (written only by rank 0)
            },
        }
        writers = {
            r: ChronosStorageWriter(root, step_id=7, store_kwargs={"view": ViewConfig(enabled=False)})
            for r in (0, 1)
        }
        for r, w in writers.items():
            w.set_up_storage_writer(is_coordinator=(r == 0), rank=r, use_collectives=True)

        def _make_wi(fqn: str, offset: tuple[int, ...], local_t: torch.Tensor, gshape: tuple[int, ...]) -> WriteItem:
            return WriteItem(
                index=MetadataIndex(fqn=fqn, offset=torch.Size(offset)),
                type=WriteItemType.SHARD,
                tensor_data=TensorWriteData(
                    chunk=ChunkStorageMetadata(
                        offsets=torch.Size(offset),
                        sizes=torch.Size(local_t.shape),
                    ),
                    properties=TensorProperties(dtype=local_t.dtype),
                    size=torch.Size(gshape),
                ),
            )

        lp0 = writers[0].prepare_local_plan(
            SavePlan(
                items=[
                    _make_wi("model.w_master", (0, 0), rank_tensors[0]["w_master"], (8, 16)),
                    _make_wi("model.w_bf16", (0, 0), rank_tensors[0]["w_bf16"], (8, 16)),
                    _make_wi("model.bias", (0,), rank_tensors[0]["bias"], (16,)),
                ]
            )
        )
        lp1 = writers[1].prepare_local_plan(
            SavePlan(
                items=[
                    _make_wi("model.w_master", (0, 8), rank_tensors[1]["w_master"], (8, 16)),
                    _make_wi("model.w_bf16", (0, 8), rank_tensors[1]["w_bf16"], (8, 16)),
                ]
            )
        )
        global_plans = writers[0].prepare_global_plan([lp0, lp1])

        class _DictSavePlanner(DefaultSavePlanner):
            def __init__(self, local_map: dict[str, torch.Tensor]) -> None:
                super().__init__()
                self._local_map = local_map

            def resolve_data(self, write_item: WriteItem) -> torch.Tensor:
                key = write_item.index.fqn.split(".", 1)[1]
                return self._local_map[key]

        planners = {r: _DictSavePlanner(rank_tensors[r]) for r in (0, 1)}
        all_results = []
        for r in (0, 1):
            fut = writers[r].write_data(global_plans[r], planners[r])
            all_results.append(fut.wait())

        md = Metadata(
            state_dict_metadata={
                "model.w_master": TensorStorageMetadata(
                    properties=TensorProperties(dtype=full_w.dtype),
                    size=torch.Size((8, 16)),
                    chunks=[
                        ChunkStorageMetadata(torch.Size((0, 0)), torch.Size((8, 8))),
                        ChunkStorageMetadata(torch.Size((0, 8)), torch.Size((8, 8))),
                    ],
                ),
                "model.w_bf16": TensorStorageMetadata(
                    properties=TensorProperties(dtype=full_bf16.dtype),
                    size=torch.Size((8, 16)),
                    chunks=[
                        ChunkStorageMetadata(torch.Size((0, 0)), torch.Size((8, 8))),
                        ChunkStorageMetadata(torch.Size((0, 8)), torch.Size((8, 8))),
                    ],
                ),
                "model.bias": TensorStorageMetadata(
                    properties=TensorProperties(dtype=repl_bias.dtype),
                    size=torch.Size((16,)),
                    chunks=[ChunkStorageMetadata(torch.Size((0,)), torch.Size((16,)))],
                ),
            }
        )
        writers[0].finish(md, all_results)
        GLOBAL_RANK_STORE_CACHE.close_root(root)

        # --- Reshard 2 -> 4 (2x2 grid: 4x8 quadrant per rank, crossing dim-0 and dim-1!) ---
        quad_offsets = [(0, 0), (0, 8), (4, 0), (4, 8)]
        for new_rank, (r0, c0) in enumerate(quad_offsets):
            dst_sd = {
                "model.w_master": torch.empty(4, 8, dtype=torch.float32),
                "model.w_bf16": torch.empty(4, 8, dtype=torch.bfloat16),
                "model.bias": torch.empty(16, dtype=torch.float32),
            }
            reader = ChronosStorageReader(root, step_id=7)
            loaded_md = reader.read_metadata()
            reader.set_up_storage_reader(loaded_md, is_coordinator=(new_rank == 0), rank=new_rank)

            load_planner = DefaultLoadPlanner()
            load_planner.set_up_planner(dst_sd, loaded_md, is_coordinator=(new_rank == 0))
            read_items = []
            read_items.extend(
                create_read_items_for_chunk_list(
                    "model.w_master",
                    cast(TensorStorageMetadata, loaded_md.state_dict_metadata["model.w_master"]),
                    [ChunkStorageMetadata(torch.Size((r0, c0)), torch.Size((4, 8)))],
                )
            )
            read_items.extend(
                create_read_items_for_chunk_list(
                    "model.w_bf16",
                    cast(TensorStorageMetadata, loaded_md.state_dict_metadata["model.w_bf16"]),
                    [ChunkStorageMetadata(torch.Size((r0, c0)), torch.Size((4, 8)))],
                )
            )
            read_items.extend(
                create_read_items_for_chunk_list(
                    "model.bias",
                    cast(TensorStorageMetadata, loaded_md.state_dict_metadata["model.bias"]),
                    [ChunkStorageMetadata(torch.Size((0,)), torch.Size((16,)))],
                )
            )
            # Align dest_index offset with local shard offset (0, 0) for local tensor target
            from torch.distributed.checkpoint.planner import LoadPlan

            fixed_items = []
            for ri in read_items:
                if ri.dest_index.fqn != "model.bias":
                    fixed_items.append(
                        type(ri)(
                            type=ri.type,
                            dest_index=MetadataIndex(fqn=ri.dest_index.fqn, offset=torch.Size((0, 0))),
                            dest_offsets=torch.Size(
                                (int(ri.dest_offsets[0]) - r0, int(ri.dest_offsets[1]) - c0)
                            ),
                            storage_index=ri.storage_index,
                            storage_offsets=ri.storage_offsets,
                            lengths=ri.lengths,
                        )
                    )
                else:
                    fixed_items.append(ri)

            load_planner.lookup_tensor = lambda idx, _sd=dst_sd: _sd[idx.fqn]  # type: ignore[method-assign]
            reader.read_data(LoadPlan(items=fixed_items), load_planner).wait()

            assert torch.equal(dst_sd["model.w_master"], full_w[r0 : r0 + 4, c0 : c0 + 8])
            assert torch.equal(
                dst_sd["model.w_bf16"].view(torch.uint16),
                full_bf16[r0 : r0 + 4, c0 : c0 + 8].view(torch.uint16),
            )
            assert torch.equal(dst_sd["model.bias"], repl_bias)

        # --- Reshard 2 -> 1 (full unsharded restore via DefaultLoadPlanner) ---
        unsharded = {
            "model.w_master": torch.empty(8, 16, dtype=torch.float32),
            "model.w_bf16": torch.empty(8, 16, dtype=torch.bfloat16),
            "model.bias": torch.empty(16, dtype=torch.float32),
        }
        load_dcp(unsharded, root, step_id=7, no_dist=True)
        assert torch.equal(unsharded["model.w_master"], full_w)
        assert torch.equal(unsharded["model.w_bf16"].view(torch.uint16), full_bf16.view(torch.uint16))
        assert torch.equal(unsharded["model.bias"], repl_bias)
    finally:
        GLOBAL_RANK_STORE_CACHE.close_root(root)


def test_dcp_crash_atomicity_ignores_uncommitted_step_without_metadata(tmp_path: Path) -> None:
    root = tmp_path / "dcp_crash"
    try:
        save_dcp({"w": torch.ones(4, 4)}, root, step_id=1, no_dist=True)
        save_dcp({"w": torch.full((4, 4), 2.0)}, root, step_id=2, no_dist=True)
        GLOBAL_RANK_STORE_CACHE.close_root(root)

        # Simulate mid-step crash: rank 0 persisted step 3 into WAL, but coordinator crashed before `.metadata`
        r0_store = SeriesStore.open(rank_store_dir(root, 0))
        adapters.ingest_torch_checkpoint(r0_store, 3, {"w": torch.full((4, 4), 99.0)})
        r0_store.close()

        assert list_dcp_steps(root) == [1, 2]
        out = {"w": torch.empty(4, 4)}
        load_dcp(out, root, step_id="latest", no_dist=True, open_recover=True)
        assert torch.equal(out["w"], torch.full((4, 4), 2.0))
    finally:
        GLOBAL_RANK_STORE_CACHE.close_root(root)
