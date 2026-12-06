"""Phase 3 tests: Megatron-Core torch_dist bridge and native 4D TPxPPxDPxEP sharded strategies."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from chronosdb import ViewConfig, adapters
from chronosdb.integrations._distributed import GLOBAL_RANK_STORE_CACHE
from chronosdb.integrations.dcp import save_dcp
from chronosdb.integrations.megatron import (
    ChronosLoadShardedStrategy,
    ChronosSaveShardedStrategy,
    consolidate_megatron_step_to_safetensors,
    list_megatron_steps,
    make_megatron_torch_dist_backend,
)


@dataclass
class MockShardedTensor:
    key: str
    data: torch.Tensor
    global_shape: tuple[int, ...]
    global_offset: tuple[int, ...]
    axis_fragmentations: tuple[int, ...] = ()
    replica_id: int | tuple[int, ...] = 0
    prepend_axis_num: int = 0
    allow_shape_mismatch: bool = False


@dataclass
class MockShardedObject:
    key: str
    data: Any
    global_shape: tuple[int, ...] = (1,)
    global_offset: tuple[int, ...] = (0,)
    replica_id: int | tuple[int, ...] = 0


def test_megatron_torch_dist_bridge_derived_rne_and_compression(tmp_path: Path) -> None:
    root = tmp_path / "meg_torch_dist"
    w_f32 = torch.linspace(-1.0, 1.0, 256, dtype=torch.float32).reshape(16, 16)
    try:
        for sid in (100, 200, 300):
            cur_f32 = w_f32 + sid * 1e-4
            cur_bf16 = cur_f32.to(torch.bfloat16)
            writer, _ = make_megatron_torch_dist_backend(
                root,
                step_id=sid,
                store_kwargs={"segment_steps": 8, "view": ViewConfig(enabled=False)},
                async_write=False,
            )
            import torch.distributed.checkpoint as dcp

            dcp.save(  # type: ignore[attr-defined]
                {
                    "optimizer.fp32_from_fp16_params.layers.0.weight": cur_f32,
                    "model.layers.0.weight": cur_bf16,
                    "optimizer.state.layers.0.weight.exp_avg": torch.zeros_like(cur_f32),
                    "optimizer.state.layers.0.weight.exp_avg_sq": torch.ones_like(cur_f32),
                },
                storage_writer=writer,
                no_dist=True,
            )
        r0 = GLOBAL_RANK_STORE_CACHE.get_if_open(root, 0)
        assert r0 is not None
        m = r0.metrics()
        assert m.blocks_derived_rne > 0
        assert m.blocks_sub_prev > 0

        _w, reader = make_megatron_torch_dist_backend(root, step_id=200)
        dst = {
            "optimizer.fp32_from_fp16_params.layers.0.weight": torch.empty_like(w_f32),
            "model.layers.0.weight": torch.empty(16, 16, dtype=torch.bfloat16),
        }
        import torch.distributed.checkpoint as dcp

        dcp.load(dst, storage_reader=reader, no_dist=True)  # type: ignore[attr-defined]
        exp_f32 = w_f32 + 200 * 1e-4
        assert torch.equal(dst["optimizer.fp32_from_fp16_params.layers.0.weight"], exp_f32)
        assert torch.equal(
            dst["model.layers.0.weight"].view(torch.uint16),
            exp_f32.to(torch.bfloat16).view(torch.uint16),
        )
    finally:
        GLOBAL_RANK_STORE_CACHE.close_root(root)


def test_megatron_native_4d_save_reshard_2x2_to_4x1_and_1x1(tmp_path: Path) -> None:
    root = tmp_path / "meg_native_4d"
    torch.manual_seed(11)

    # Global tensors:
    # - column-parallel MLP fc1: (16, 8) sharded on dim 0 across TP=2 and stacked across PP=2 -> (2, 16, 8)
    #   or 2D (16, 16) + 3D MoE experts (4, 8, 12) (EP=2, TP=2) + replicated layernorm (16,)
    full_fc1_f32 = torch.randn(16, 16, dtype=torch.float32)
    full_fc1_bf16 = full_fc1_f32.to(torch.bfloat16)
    u16 = full_fc1_bf16.view(torch.uint16).clone()
    u16[2, 3] = 0x8000
    u16[11, 13] = 0x7FC1
    full_fc1_bf16 = u16.view(torch.bfloat16)

    full_moe_experts = torch.arange(4 * 8 * 12, dtype=torch.float32).reshape(4, 8, 12).to(torch.bfloat16)
    full_ln = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)

    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    full_fp8 = torch.arange(64, dtype=torch.uint8).reshape(8, 8).view(fp8_dt) if fp8_dt is not None else None

    try:
        with adapters.PinnedBufferPool(max_bytes=2 * 1024 * 1024, pin_memory=False) as pool:
            for iter_id in (10, 20):
                step_fc1_f32 = full_fc1_f32 + (iter_id * 1e-3)
                step_fc1_bf16 = full_fc1_bf16
                # 4 ranks: (pp, tp) in {(0,0)->0, (0,1)->1, (1,0)->2, (1,1)->3}
                # pp splits dim 0 of fc1 (8 rows per pp), tp splits dim 1 of fc1 (8 cols per tp)
                # MoE experts (4, 8, 12): EP=2 (2 experts per pp), TP=2 (6 cols per tp)
                reqs = []
                for pp in range(2):
                    for tp in range(2):
                        rank = pp * 2 + tp
                        r0, c0 = pp * 8, tp * 8
                        e0, ec0 = pp * 2, tp * 6
                        fc1_f32_shard = step_fc1_f32[r0 : r0 + 8, c0 : c0 + 8].clone()
                        fc1_bf16_shard = step_fc1_bf16[r0 : r0 + 8, c0 : c0 + 8].clone()
                        moe_shard = full_moe_experts[e0 : e0 + 2, :, ec0 : ec0 + 6].clone()

                        sd: dict[str, Any] = {
                            "optimizer": {
                                "fp32_from_fp16_params": {
                                    "model.mlp.fc1.weight": MockShardedTensor(
                                        key="optimizer.fp32_from_fp16_params.model.mlp.fc1.weight",
                                        data=fc1_f32_shard,
                                        global_shape=(16, 16),
                                        global_offset=(r0, c0),
                                        replica_id=(0, 0),
                                    )
                                },
                                "state": {
                                    "model.mlp.fc1.weight": {
                                        "exp_avg": MockShardedTensor(
                                            key="optimizer.state.model.mlp.fc1.weight.exp_avg",
                                            data=torch.zeros(8, 8, dtype=torch.float32),
                                            global_shape=(16, 16),
                                            global_offset=(r0, c0),
                                        ),
                                        "exp_avg_sq": MockShardedTensor(
                                            key="optimizer.state.model.mlp.fc1.weight.exp_avg_sq",
                                            data=torch.ones(8, 8, dtype=torch.float32),
                                            global_shape=(16, 16),
                                            global_offset=(r0, c0),
                                        ),
                                    }
                                },
                            },
                            "model": {
                                "mlp.fc1.weight": MockShardedTensor(
                                    key="model.mlp.fc1.weight",
                                    data=fc1_bf16_shard,
                                    global_shape=(16, 16),
                                    global_offset=(r0, c0),
                                    replica_id=(0, 0),
                                ),
                                "moe.experts.weight": MockShardedTensor(
                                    key="model.moe.experts.weight",
                                    data=moe_shard,
                                    global_shape=(4, 8, 12),
                                    global_offset=(e0, 0, ec0),
                                    replica_id=(0, 0),
                                ),
                                # Replicated layernorm: only rank 0 has replica_id=0; ranks 1..3 have replica_id=(0, rank)
                                "ln.weight": MockShardedTensor(
                                    key="model.ln.weight",
                                    data=full_ln.clone(),
                                    global_shape=(16,),
                                    global_offset=(0,),
                                    replica_id=(0, 0) if rank == 0 else (0, rank),
                                ),
                            },
                            "rng_state": MockShardedObject(
                                key="rng_state",
                                data={"rank": rank, "seed": 1000 + rank + iter_id},
                                global_shape=(4,),
                                global_offset=(rank,),
                                replica_id=0,
                            ),
                        }
                        if full_fp8 is not None and tp == 0 and pp == 0:
                            sd["model"]["fp8_scale"] = MockShardedTensor(
                                key="model.fp8_scale",
                                data=full_fp8.clone(),
                                global_shape=(8, 8),
                                global_offset=(0, 0),
                                replica_id=0,
                            )

                        strat = ChronosSaveShardedStrategy(
                            root,
                            store_kwargs={"segment_steps": 8, "view": ViewConfig(enabled=False)},
                            pinned_pool=pool,
                            rank=rank,
                            world_size=4,
                        )
                        reqs.append(strat.async_save(sd, tmp_path / f"iter_{iter_id:07d}"))

                # Wait all ranks before running rank 0 finalize_fn
                for req in reqs:
                    if req.async_fn is not None:
                        req.async_fn()
                for req in reqs:
                    for fn in req.finalize_fns:
                        fn()

            assert list_megatron_steps(root) == [10, 20]

            # Verify rank 1 skipped non-main replica 'ln.weight', and rank 0 activated DERIVED_RNE & SUB_PREV
            r0_store = GLOBAL_RANK_STORE_CACHE.get_if_open(root, 0)
            r1_store = GLOBAL_RANK_STORE_CACHE.get_if_open(root, 1)
            assert r0_store is not None and r1_store is not None
            r0_metrics = r0_store.metrics()
            assert r0_metrics.blocks_derived_rne > 0
            assert r0_metrics.blocks_sub_prev > 0
            r1_names = {s.name for s in r1_store.list_step_tensors(20)}
            assert "ln.weight" not in r1_names

            # Metadata inspection (O(1), no tensor payload decode)
            loader = ChronosLoadShardedStrategy(root, step_id=20)
            md = loader.load_sharded_metadata(tmp_path / "iter_0000020")
            assert md["model.mlp.fc1.weight"]["global_shape"] == (16, 16)
            assert md["model.moe.experts.weight"]["global_shape"] == (4, 8, 12)

            # Reshard 2x2 -> TP=4 x PP=1 (fc1 split into 4 column slices (16, 4); moe split into (4, 8, 3))
            exp20_fc1_f32 = full_fc1_f32 + 20 * 1e-3
            for new_tp in range(4):
                req_sd: dict[str, Any] = {
                    "fc1_f32": MockShardedTensor(
                        key="optimizer.fp32_from_fp16_params.model.mlp.fc1.weight",
                        data=torch.empty(16, 4, dtype=torch.float32),
                        global_shape=(16, 16),
                        global_offset=(0, new_tp * 4),
                    ),
                    "fc1_bf16": MockShardedTensor(
                        key="model.mlp.fc1.weight",
                        data=torch.empty(16, 4, dtype=torch.bfloat16),
                        global_shape=(16, 16),
                        global_offset=(0, new_tp * 4),
                    ),
                    "moe": MockShardedTensor(
                        key="model.moe.experts.weight",
                        data=torch.empty(4, 8, 3, dtype=torch.bfloat16),
                        global_shape=(4, 8, 12),
                        global_offset=(0, 0, new_tp * 3),
                    ),
                    "ln": MockShardedTensor(
                        key="model.ln.weight",
                        data=torch.empty(16, dtype=torch.float32),
                        global_shape=(16,),
                        global_offset=(0,),
                    ),
                    "rng": MockShardedObject(
                        key="rng_state",
                        data=None,
                        global_shape=(4,),
                        global_offset=(new_tp,),
                    ),
                }
                if full_fp8 is not None:
                    req_sd["fp8"] = MockShardedTensor(
                        key="model.fp8_scale",
                        data=torch.empty(8, 8, dtype=fp8_dt),
                        global_shape=(8, 8),
                        global_offset=(0, 0),
                    )
                loader.load(req_sd, tmp_path / "iter_0000020")
                assert torch.equal(req_sd["fc1_f32"].data, exp20_fc1_f32[:, new_tp * 4 : (new_tp + 1) * 4])
                assert torch.equal(
                    req_sd["fc1_bf16"].data.view(torch.uint16),
                    full_fc1_bf16[:, new_tp * 4 : (new_tp + 1) * 4].view(torch.uint16),
                )
                assert torch.equal(
                    req_sd["moe"].data.view(torch.uint16),
                    full_moe_experts[:, :, new_tp * 3 : (new_tp + 1) * 3].view(torch.uint16),
                )
                assert torch.equal(req_sd["ln"].data, full_ln)
                assert req_sd["rng"].data == {"rank": new_tp, "seed": 1000 + new_tp + 20}
                if full_fp8 is not None:
                    assert torch.equal(req_sd["fp8"].data.view(torch.uint8), full_fp8.view(torch.uint8))

            # Reshard 2x2 -> TP=1 x PP=1 (full unsharded restore) + offline consolidation
            full_req = {
                "fc1_bf16": MockShardedTensor(
                    key="model.mlp.fc1.weight",
                    data=torch.empty(16, 16, dtype=torch.bfloat16),
                    global_shape=(16, 16),
                    global_offset=(0, 0),
                )
            }
            ChronosLoadShardedStrategy(root, step_id="latest").load(full_req, tmp_path / "latest")
            assert torch.equal(full_req["fc1_bf16"].data.view(torch.uint16), full_fc1_bf16.view(torch.uint16))

            out_st = consolidate_megatron_step_to_safetensors(root, "latest", tmp_path / "meg_export")
            with safe_open(str(out_st), framework="pt", device="cpu") as sf:
                assert "optimizer.fp32_from_fp16_params.model.mlp.fc1.weight" not in sf.keys()
                assert torch.equal(sf.get_tensor("model.mlp.fc1.weight").view(torch.uint16), full_fc1_bf16.view(torch.uint16))
                assert torch.equal(
                    sf.get_tensor("model.moe.experts.weight").view(torch.uint16),
                    full_moe_experts.view(torch.uint16),
                )
                assert torch.equal(sf.get_tensor("model.ln.weight"), full_ln)
    finally:
        GLOBAL_RANK_STORE_CACHE.close_root(root)
        _ = save_dcp
