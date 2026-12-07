"""End-to-end tests for Phase 4 Hugging Face Ecosystem integrations."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file as load_safetensors_torch

from chronosdb import SeriesStore, ViewConfig
from chronosdb.integrations.hf import (
    HF_FILE_RECORD_PREFIX,
    ChronosAccelerateCheckpointer,
    ChronosPeftCheckpointer,
    ChronosTrainerCallback,
    average_steps_to_hf,
    export_hf_checkpoint,
    ingest_hf_checkpoint_dir,
    load_hf_model_from_chronos,
    parse_max_shard_size,
    push_step_to_hub,
    resume_trainer_from_chronos,
)
from chronosdb.io_safetensors import write_safetensors_raw
from chronosdb.types import TensorInput


def _make_bf16_bits(bits: list[int], shape: tuple[int, ...]) -> torch.Tensor:
    arr = np.array(bits, dtype=np.uint16).reshape(shape)
    return torch.from_numpy(arr).view(torch.bfloat16)


def _tensor_to_input(name: str, tensor: torch.Tensor, *, tensor_class: str = "master") -> TensorInput:
    t = tensor.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        return TensorInput(name, t.view(torch.uint16).numpy(), tensor_class=tensor_class, dtype="bf16", shape=t.shape)
    return TensorInput(name, t.numpy(), tensor_class=tensor_class)


def _write_mock_hf_sharded_dir(
    out_dir: Path,
    tensors: dict[str, torch.Tensor],
    *,
    num_shards: int = 3,
    extra_files: dict[str, bytes] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = sorted(tensors.keys())
    chunks = [keys[i::num_shards] for i in range(num_shards)]
    chunks = [c for c in chunks if c]
    n = len(chunks)
    weight_map: dict[str, str] = {}
    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    for idx, klist in enumerate(chunks, start=1):
        fname = f"model-{idx:05d}-of-{n:05d}.safetensors"
        write_safetensors_raw(
            out_dir / fname,
            {k: _tensor_to_input(k, tensors[k]) for k in klist},
            metadata={"format": "pt"},
        )
        for k in klist:
            weight_map[k] = fname
    index_obj = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_obj, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    if extra_files:
        for rel, payload in extra_files.items():
            target = out_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
    return index_obj


def test_parse_max_shard_size() -> None:
    assert parse_max_shard_size("5GB") == 5_000_000_000
    assert parse_max_shard_size("2GiB") == 2 * 1024**3
    assert parse_max_shard_size("500MB") == 500_000_000
    assert parse_max_shard_size(4096) == 4096
    with pytest.raises(ValueError):
        parse_max_shard_size("0GB")
    with pytest.raises(ValueError):
        parse_max_shard_size("not_a_size")


def test_sharded_hf_ingest_export_bit_exact_and_aux_files(tmp_path: Path) -> None:
    src_dir = tmp_path / "hf_src"
    bf16_special = _make_bf16_bits(
        [0x3F80, 0x8000, 0x0001, 0x7FC1, 0xBF80, 0x0000, 0x3C00, 0x7BFE] * 16,
        (8, 16),
    )
    orig_tensors: dict[str, torch.Tensor] = {
        "model.embed.weight": bf16_special,
        "model.layers.0.proj.weight": torch.randn(32, 32, dtype=torch.float32),
        "model.layers.1.proj.weight": torch.randn(32, 32, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(32, dtype=torch.float32),
        "model.step_counter": torch.tensor([7, 11], dtype=torch.int64),
        "model.rotary.inv_freq": torch.linspace(1.0, 0.1, 16, dtype=torch.float32),
    }
    cfg_bytes = json.dumps({"architectures": ["TinyTestModel"], "hidden_size": 32}).encode("utf-8")
    tok_bytes = json.dumps({"version": "1.0", "model": {"type": "BPE"}}).encode("utf-8")
    _write_mock_hf_sharded_dir(
        src_dir,
        orig_tensors,
        num_shards=3,
        extra_files={
            "config.json": cfg_bytes,
            "tokenizer/tokenizer.json": tok_bytes,
        },
    )

    with SeriesStore.create(tmp_path / "store", view=ViewConfig(enabled=False)) as store:
        ingest_hf_checkpoint_dir(store, step_id=10, dir_path=src_dir)
        store.flush()

        # Re-export sharded into small ~2KB shards -> forces multi-shard index output
        out_sharded = tmp_path / "hf_sharded_out"
        index_path = export_hf_checkpoint(store, 10, out_sharded, max_shard_size="2KB")
        assert index_path.name == "model.safetensors.index.json"
        idx_obj = json.loads(index_path.read_text(encoding="utf-8"))
        assert len(set(idx_obj["weight_map"].values())) >= 2
        assert (out_sharded / "config.json").read_bytes() == cfg_bytes
        assert (out_sharded / "tokenizer/tokenizer.json").read_bytes() == tok_bytes

        reloaded: dict[str, torch.Tensor] = {}
        for fname in set(idx_obj["weight_map"].values()):
            reloaded.update(load_safetensors_torch(str(out_sharded / fname)))

        assert set(reloaded.keys()) == set(orig_tensors.keys())
        # Strict bit-exact bf16 special values check (NaN payload, -0.0, subnormals)
        assert np.array_equal(
            reloaded["model.embed.weight"].view(torch.uint16).numpy(),
            orig_tensors["model.embed.weight"].view(torch.uint16).numpy(),
        )
        assert torch.equal(
            reloaded["model.layers.0.proj.weight"],
            orig_tensors["model.layers.0.proj.weight"],
        )
        assert torch.equal(
            reloaded["model.step_counter"],
            orig_tensors["model.step_counter"],
        )

        # Single-shard export emits model.safetensors directly
        out_single = tmp_path / "hf_single_out"
        single_path = export_hf_checkpoint(store, 10, out_single, max_shard_size="1GB")
        assert single_path == out_single / "model.safetensors"
        assert not (out_single / "model.safetensors.index.json").exists()


def test_average_steps_to_hf_sharded(tmp_path: Path) -> None:
    d1 = tmp_path / "s1"
    d2 = tmp_path / "s2"
    t1 = {
        "w_bf16": torch.full((16, 16), 2.0, dtype=torch.bfloat16),
        "w_f32": torch.full((16, 16), 1.0, dtype=torch.float32),
        "buf_i64": torch.tensor([1, 2], dtype=torch.int64),
    }
    t2 = {
        "w_bf16": torch.full((16, 16), 6.0, dtype=torch.bfloat16),
        "w_f32": torch.full((16, 16), 5.0, dtype=torch.float32),
        "buf_i64": torch.tensor([9, 10], dtype=torch.int64),
    }
    _write_mock_hf_sharded_dir(d1, t1, num_shards=2, extra_files={"config.json": b'{"step":1}'})
    _write_mock_hf_sharded_dir(d2, t2, num_shards=2, extra_files={"config.json": b'{"step":2}'})

    with SeriesStore.create(tmp_path / "store", view=ViewConfig(enabled=False)) as store:
        ingest_hf_checkpoint_dir(store, 1, d1)
        ingest_hf_checkpoint_dir(store, 2, d2)

        avg_dir = tmp_path / "avg_out"
        # weights [0.25, 0.75]: bf16 -> 0.25*2 + 0.75*6 = 5.0; f32 -> 0.25*1 + 0.75*5 = 4.0
        idx = average_steps_to_hf(
            store,
            [1, 2],
            avg_dir,
            weights=[1.0, 3.0],
            max_shard_size="1KB",
        )
        assert idx.name == "model.safetensors.index.json"
        assert (avg_dir / "config.json").read_bytes() == b'{"step":2}'

        loaded_idx = json.loads(idx.read_text(encoding="utf-8"))
        out_tensors: dict[str, torch.Tensor] = {}
        for fname in set(loaded_idx["weight_map"].values()):
            out_tensors.update(load_safetensors_torch(str(avg_dir / fname)))

        assert torch.allclose(out_tensors["w_bf16"].float(), torch.full((16, 16), 5.0))
        assert torch.allclose(out_tensors["w_f32"], torch.full((16, 16), 4.0))
        assert torch.equal(out_tensors["buf_i64"], torch.tensor([9, 10], dtype=torch.int64))


def test_export_hf_rejects_path_traversal(tmp_path: Path) -> None:
    with SeriesStore.create(tmp_path / "store", view=ViewConfig(enabled=False)) as store:
        store.ingest_step(
            1,
            [TensorInput("w", np.ones((4, 4), dtype=np.float32))],
            small_records={f"{HF_FILE_RECORD_PREFIX}../escape.txt": b"pwned"},
        )
        with pytest.raises(ValueError, match="traversal"):
            export_hf_checkpoint(store, 1, tmp_path / "out_dir")
        assert not (tmp_path / "escape.txt").exists()

    with SeriesStore.create(tmp_path / "store_abs", view=ViewConfig(enabled=False)) as store:
        store.ingest_step(
            1,
            [TensorInput("w", np.ones((4, 4), dtype=np.float32))],
            small_records={f"{HF_FILE_RECORD_PREFIX}/tmp/evil.txt": b"pwned"},
        )
        with pytest.raises(ValueError, match="traversal"):
            export_hf_checkpoint(store, 1, tmp_path / "out_abs")


@dataclass
class _MockTrainerState:
    global_step: int = 0
    epoch: float = 0.0
    best_metric: float | None = None


def test_chronos_trainer_callback_save_forensics_export_and_resume(tmp_path: Path) -> None:
    torch.manual_seed(123)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 8))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    ckpt_dir = tmp_path / "trainer_ckpts"
    final_hf = tmp_path / "final_hf"
    cb = ChronosTrainerCallback(
        ckpt_dir,
        async_save=True,
        pinned_pool_bytes=16 * 1024 * 1024,
        log_forensics=True,
        export_final_hf_dir=final_hf,
    )

    state = _MockTrainerState()
    for step in (1, 2):
        x = torch.randn(4, 16)
        loss = model(x).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        state.global_step = step * 10
        state.epoch = float(step)
        state.best_metric = float(step) * 0.1
        cb.on_save(None, state, None, model=model, optimizer=optimizer, lr_scheduler=scheduler)

    # Snapshot exact reference right after step 20 before calling on_train_end (async-safe!)
    expected_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    expected_opt = {
        k: {sk: (sv.clone() if isinstance(sv, torch.Tensor) else sv) for sk, sv in v.items()}
        for k, v in optimizer.state_dict()["state"].items()
    }
    expected_lr = scheduler.get_last_lr()
    cb.on_train_end(None, state, None, model=model, optimizer=optimizer, lr_scheduler=scheduler)
    expected_rand_py = random.random()
    expected_rand_torch = torch.rand(4)

    assert len(cb.forensics_history) == 2
    assert (final_hf / "model.safetensors").is_file()

    # Clobber fresh instances & restore
    fresh_model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 8))
    with torch.no_grad():
        for p in fresh_model.parameters():
            p.zero_()
    fresh_opt = torch.optim.AdamW(fresh_model.parameters(), lr=9e-1)
    fresh_sched = torch.optim.lr_scheduler.StepLR(fresh_opt, step_size=5, gamma=0.5)

    restored_state = resume_trainer_from_chronos(
        ckpt_dir,
        fresh_model,
        optimizer=fresh_opt,
        lr_scheduler=fresh_sched,
        step_id="latest",
    )
    assert restored_state["global_step"] == 20
    assert restored_state["epoch"] == 2.0
    for k, v in expected_sd.items():
        assert torch.equal(fresh_model.state_dict()[k], v)
    assert fresh_sched.get_last_lr() == expected_lr

    restored_opt_state = fresh_opt.state_dict()["state"]
    assert len(restored_opt_state) == len(expected_opt)
    for k, sdict in expected_opt.items():
        for field_name, val in sdict.items():
            if isinstance(val, torch.Tensor):
                assert torch.equal(restored_opt_state[k][field_name], val)

    assert random.random() == expected_rand_py
    assert torch.equal(torch.rand(4), expected_rand_torch)


class _CounterState:
    def __init__(self, count: int = 0) -> None:
        self.count = count

    def state_dict(self) -> dict[str, int]:
        return {"count": self.count}

    def load_state_dict(self, sd: dict[str, int]) -> None:
        self.count = int(sd["count"])


class _MockAccelerator:
    def __init__(self, models: list[Any], optimizers: list[Any], schedulers: list[Any], customs: list[Any]) -> None:
        self._models = models
        self._optimizers = optimizers
        self._schedulers = schedulers
        self._custom_objects = customs
        self.is_main_process = True


def test_chronos_accelerate_checkpointer(tmp_path: Path) -> None:
    model = nn.Linear(8, 4, dtype=torch.bfloat16)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.9)
    counter = _CounterState(42)

    (model(torch.randn(2, 8, dtype=torch.bfloat16))).sum().backward()
    opt.step()
    sched.step()
    expected_w = model.weight.detach().clone()

    acc = _MockAccelerator([model], [opt], [sched], [counter])
    with ChronosAccelerateCheckpointer(tmp_path / "acc_store", async_save=False) as ckpt:
        ckpt.save_state(acc, step_id=5)

    # Reset everything cleanly
    model2 = nn.Linear(8, 4, dtype=torch.bfloat16)
    with torch.no_grad():
        model2.weight.zero_()
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-5)
    sched2 = torch.optim.lr_scheduler.ExponentialLR(opt2, gamma=0.9)
    counter2 = _CounterState(0)
    acc2 = _MockAccelerator([model2], [opt2], [sched2], [counter2])

    with ChronosAccelerateCheckpointer(tmp_path / "acc_store") as ckpt:
        loaded_sid = ckpt.load_state(acc2, step_id="latest")

    assert loaded_sid == 5
    assert counter2.count == 42
    assert torch.equal(model2.weight, expected_w)
    assert sched2.get_last_lr() == sched.get_last_lr()


class _TinyPeftLikeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.base_weight = nn.Parameter(torch.full((16, 16), 3.25), requires_grad=False)
        self.lora_A = nn.Parameter(torch.randn(4, 16), requires_grad=True)
        self.lora_B = nn.Parameter(torch.randn(16, 4), requires_grad=True)
        self.peft_config = {"default": {"peft_type": "LORA", "r": 4, "lora_alpha": 8}}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.base_weight.t() + (x @ self.lora_A.t()) @ self.lora_B.t()


def test_chronos_peft_checkpointer_delta_only_and_export(tmp_path: Path) -> None:
    model = _TinyPeftLikeModel()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    out = model(torch.randn(3, 16))
    out.sum().backward()
    opt.step()

    saved_a = model.lora_A.detach().clone()
    saved_b = model.lora_B.detach().clone()

    peft_root = tmp_path / "peft_ckpts"
    with ChronosPeftCheckpointer(peft_root, async_save=False) as ckpt:
        ckpt.save(step_id=7, model=model, optimizer=opt)

    # Confirm base_weight was NOT stored in the adapter step
    with SeriesStore.open(peft_root / "ranks" / "rank_00000") as st:
        names = {s.name for s in st.list_step_tensors(7)}
        assert "lora_A" in names
        assert "lora_B" in names
        assert "base_weight" not in names

    # Clobber base + LoRA on restored model, load adapter only -> base stays intact, LoRA restores!
    model2 = _TinyPeftLikeModel()
    with torch.no_grad():
        model2.base_weight.fill_(9.5)
        model2.lora_A.zero_()
        model2.lora_B.zero_()
    opt2 = torch.optim.AdamW([p for p in model2.parameters() if p.requires_grad], lr=1e-2)

    with ChronosPeftCheckpointer(peft_root) as ckpt:
        meta = ckpt.load(model2, opt2, step_id=7)
        assert meta["adapter_name"] == "default"
        assert torch.equal(model2.lora_A, saved_a)
        assert torch.equal(model2.lora_B, saved_b)
        assert torch.equal(model2.base_weight, torch.full((16, 16), 9.5))

        adapter_dir = tmp_path / "adapter_export"
        adapter_file = ckpt.export_peft_adapter(7, adapter_dir)
        assert adapter_file == adapter_dir / "adapter_model.safetensors"
        cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
        assert cfg["r"] == 4


class _TinyConfigModel(nn.Module):
    def __init__(self, in_dim: int = 8, out_dim: int = 4) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, dtype=torch.bfloat16)


class _FakeHfApi:
    def __init__(self) -> None:
        self.created_repos: list[tuple[str, bool]] = []
        self.uploads: list[tuple[str, str, list[str]]] = []

    def create_repo(self, *, repo_id: str, private: bool = False, exist_ok: bool = True) -> None:
        self.created_repos.append((repo_id, private))

    def upload_folder(
        self,
        *,
        folder_path: str,
        repo_id: str,
        commit_message: str | None = None,
        revision: str | None = None,
    ) -> dict[str, Any]:
        files = sorted(p.relative_to(folder_path).as_posix() for p in Path(folder_path).rglob("*") if p.is_file())
        self.uploads.append((repo_id, str(commit_message), files))
        return {"repo_id": repo_id, "files": files}


def test_load_hf_model_and_push_step_to_hub(tmp_path: Path) -> None:
    ref_model = _TinyConfigModel(in_dim=8, out_dim=4)
    src_dir = tmp_path / "src_hf"
    cfg = {"in_dim": 8, "out_dim": 4}
    _write_mock_hf_sharded_dir(
        src_dir,
        {k: v.detach() for k, v in ref_model.state_dict().items()},
        num_shards=1,
        extra_files={"config.json": json.dumps(cfg).encode("utf-8")},
    )

    with SeriesStore.create(tmp_path / "hub_store", view=ViewConfig(enabled=False)) as store:
        ingest_hf_checkpoint_dir(store, step_id=3, dir_path=src_dir)

        hydrated = load_hf_model_from_chronos(
            store,
            step_id=3,
            model_factory=lambda c: _TinyConfigModel(in_dim=c["in_dim"], out_dim=c["out_dim"]),
            strict=True,
        )
        for k, v in ref_model.state_dict().items():
            assert torch.equal(hydrated.state_dict()[k], v)

        fake_hub = _FakeHfApi()
        res = push_step_to_hub(
            store,
            3,
            "org/tiny-chronos-model",
            max_shard_size="1MB",
            hf_api=fake_hub,
        )
        assert fake_hub.created_repos == [("org/tiny-chronos-model", False)]
        assert "config.json" in res["files"]
        assert any(f.endswith(".safetensors") for f in res["files"])


def test_hf_fqn_restoration_fp8_roundtrip_and_trainer_config_tie_weights(tmp_path: Path) -> None:
    class _InnerModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(8, 8, bias=False)])
            self.register_buffer("step", torch.tensor([42], dtype=torch.int64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.layers[0](x)

    class _PrefixedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _InnerModel()
            self.config = {"hidden_size": 8, "architectures": ["PrefixedTiny"]}

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.model(x)

    m = _PrefixedModel()
    opt = torch.optim.AdamW(m.parameters(), lr=torch.tensor(1e-3))
    m(torch.randn(2, 8)).sum().backward()
    opt.step()

    ckpt_dir = tmp_path / "prefixed_trainer"
    final_hf = tmp_path / "prefixed_final"
    cb = ChronosTrainerCallback(
        ckpt_dir,
        async_save=False,
        log_forensics=True,
        export_final_hf_dir=final_hf,
    )
    state = _MockTrainerState(global_step=5, epoch=1.0)
    cb.on_save(None, state, None, model=m, optimizer=opt)
    cb.on_save(None, _MockTrainerState(global_step=6, epoch=1.5), None, model=m, optimizer=opt)
    # Sync mode must record exactly once per on_save (no duplicate forensics)
    assert len(cb.forensics_history) == 2

    expected_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
    cb.on_train_end(None, state, None, model=m, optimizer=opt)

    exported = load_safetensors_torch(str(final_hf / "model.safetensors"))
    assert set(exported.keys()) == {"model.layers.0.weight", "model.step"}
    assert (final_hf / "config.json").is_file()

    # Restore via load_hf_model_from_chronos with use_empty_weights=False and strict=True
    hydrated = load_hf_model_from_chronos(
        ckpt_dir,
        step_id=6,
        model_factory=lambda _c: _PrefixedModel(),
        use_empty_weights=False,
        strict=True,
    )
    for k, v in expected_sd.items():
        assert torch.equal(hydrated.state_dict()[k], v)

    # Verify legitimate `.step` buffer and 0-D tensor `lr` restore cleanly
    m2 = _PrefixedModel()
    with torch.no_grad():
        layer0 = m2.model.layers[0]
        assert isinstance(layer0, nn.Linear)
        layer0.weight.zero_()
        step_buf = m2.model.get_buffer("step")
        step_buf.zero_()
    opt2 = torch.optim.AdamW(m2.parameters(), lr=torch.tensor(9e-1))
    resume_trainer_from_chronos(ckpt_dir, m2, optimizer=opt2, step_id=6)
    assert torch.equal(m2.model.get_buffer("step"), torch.tensor([42], dtype=torch.int64))
    assert torch.equal(opt2.param_groups[0]["lr"], torch.tensor(1e-3))

    # Average steps to HF preserves original `model.layers.*` FQN and excludes optimizer states
    with SeriesStore.open(ckpt_dir / "ranks" / "rank_00000") as st:
        avg_dir = tmp_path / "prefixed_avg"
        avg_file = average_steps_to_hf(st, [5, 6], avg_dir)
        avg_loaded = load_safetensors_torch(str(avg_file))
        assert set(avg_loaded.keys()) == {"model.layers.0.weight", "model.step"}

    # FP8 safetensors ingest + export + average roundtrip
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    if fp8_dt is not None:
        from chronosdb.io_safetensors import export_step_to_safetensors, ingest_safetensors_file

        raw_u8 = torch.arange(16, dtype=torch.uint8).reshape(4, 4)
        fp8_t = raw_u8.view(fp8_dt)
        fp8_src = tmp_path / "fp8_src.safetensors"
        from safetensors.torch import save_file as st_save_file

        st_save_file({"model.fp8_w": fp8_t}, str(fp8_src))
        with SeriesStore.create(tmp_path / "fp8_store", view=ViewConfig(enabled=False)) as s:
            ingest_safetensors_file(s, 1, fp8_src)
            fp8_out = tmp_path / "fp8_out.safetensors"
            export_step_to_safetensors(s, 1, fp8_out)
            reloaded_fp8 = load_safetensors_torch(str(fp8_out))
            assert reloaded_fp8["model.fp8_w"].dtype == fp8_dt
            assert torch.equal(reloaded_fp8["model.fp8_w"].view(torch.uint8), raw_u8)


def test_hf_accelerate_multi_model_and_zero_models(tmp_path: Path) -> None:
    l1 = nn.Linear(4, 4, bias=False)
    l2 = nn.Linear(4, 2, bias=False)
    m1 = nn.Sequential(l1)
    m2 = nn.Sequential(l2)
    opt = torch.optim.AdamW(list(m1.parameters()) + list(m2.parameters()), lr=1e-2)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
    (m2(m1(torch.randn(2, 4)))).sum().backward()
    opt.step()
    sched.step()

    exp1 = l1.weight.detach().clone()
    exp2 = l2.weight.detach().clone()

    acc = _MockAccelerator([m1, m2], [opt], [sched], [])
    with ChronosAccelerateCheckpointer(tmp_path / "acc_multi", async_save=False) as ckpt:
        ckpt.save_state(acc, step_id=1)

    l1_b = nn.Linear(4, 4, bias=False)
    l2_b = nn.Linear(4, 2, bias=False)
    m1_b = nn.Sequential(l1_b)
    m2_b = nn.Sequential(l2_b)
    with torch.no_grad():
        l1_b.weight.zero_()
        l2_b.weight.zero_()
    opt_b = torch.optim.AdamW(list(m1_b.parameters()) + list(m2_b.parameters()), lr=1.0)
    sched_b = torch.optim.lr_scheduler.StepLR(opt_b, step_size=2, gamma=0.5)
    acc_b = _MockAccelerator([m1_b, m2_b], [opt_b], [sched_b], [])
    with ChronosAccelerateCheckpointer(tmp_path / "acc_multi") as ckpt:
        ckpt.load_state(acc_b, step_id=1)
    assert torch.equal(l1_b.weight, exp1)
    assert torch.equal(l2_b.weight, exp2)
    assert sched_b.get_last_lr() == sched.get_last_lr()

    # Zero-model state save/load
    counter = _CounterState(99)
    acc_empty = _MockAccelerator([], [], [], [counter])
    with ChronosAccelerateCheckpointer(tmp_path / "acc_empty", async_save=False) as ckpt:
        ckpt.save_state(acc_empty, step_id=1)
    counter2 = _CounterState(0)
    with ChronosAccelerateCheckpointer(tmp_path / "acc_empty") as ckpt:
        ckpt.load_state(_MockAccelerator([], [], [], [counter2]), step_id=1)
    assert counter2.count == 99


def test_hf_peft_multi_adapter_filtering_and_key_normalization(tmp_path: Path) -> None:
    class _MultiAdapterModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = nn.Parameter(torch.ones(4, 4), requires_grad=False)
            self.layer = nn.Module()
            a_a = nn.Linear(4, 2, bias=False)
            a_b = nn.Linear(4, 2, bias=False)
            b_a = nn.Linear(2, 4, bias=False)
            b_b = nn.Linear(2, 4, bias=False)
            with torch.no_grad():
                a_a.weight.fill_(1.5)
                a_b.weight.fill_(7.5)
                b_a.weight.fill_(2.5)
                b_b.weight.fill_(8.5)
            self.layer.lora_A = nn.ModuleDict({"adapter_a": a_a, "adapter_b": a_b})
            self.layer.lora_B = nn.ModuleDict({"adapter_a": b_a, "adapter_b": b_b})
            self.peft_config = {
                "adapter_a": {"peft_type": "LORA", "r": 2},
                "adapter_b": {"peft_type": "LORA", "r": 2},
            }

    model = _MultiAdapterModel()
    root = tmp_path / "peft_multi"
    with ChronosPeftCheckpointer(root, async_save=False) as ckpt:
        ckpt.save(1, model, adapter_name="adapter_a")
        out_dir = tmp_path / "peft_multi_export"
        st_path = ckpt.export_peft_adapter(1, out_dir)

    exported = load_safetensors_torch(str(st_path))
    assert set(exported.keys()) == {"layer.lora_A.weight", "layer.lora_B.weight"}
    assert torch.equal(exported["layer.lora_A.weight"], torch.full((2, 4), 1.5))
    assert torch.equal(exported["layer.lora_B.weight"], torch.full((4, 2), 2.5))


def test_hf_hub_tied_weights_and_strict_checks(tmp_path: Path) -> None:
    class _TiedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(8, 4)
            self.head = nn.Linear(4, 8, bias=False)
            self.tie_weights()

        def tie_weights(self) -> None:
            self.head.weight = self.embed.weight

    ref = _TiedModel()
    src_dir = tmp_path / "tied_src"
    # Save deduplicated state_dict (as safetensors does when weights are tied)
    _write_mock_hf_sharded_dir(
        src_dir,
        {"embed.weight": ref.embed.weight.detach().clone()},
        num_shards=1,
        extra_files={"config.json": b"{}"},
    )
    with SeriesStore.create(tmp_path / "tied_store", view=ViewConfig(enabled=False)) as st:
        ingest_hf_checkpoint_dir(st, 1, src_dir)
        hydrated = load_hf_model_from_chronos(
            st,
            1,
            model_factory=lambda _c: _TiedModel(),
            use_empty_weights=False,
            strict=True,
        )
        assert hydrated.head.weight.data_ptr() == hydrated.embed.weight.data_ptr()
        assert torch.equal(hydrated.head.weight, ref.embed.weight)

        # Extra unexpected tensor triggers RuntimeError when strict=True
        st.ingest_step(
            2,
            [
                TensorInput("embed.weight", ref.embed.weight.detach().numpy()),
                TensorInput("unexpected.bias", np.zeros((4,), dtype=np.float32)),
            ],
            small_records={f"{HF_FILE_RECORD_PREFIX}config.json": b"{}"},
        )
        with pytest.raises(RuntimeError, match="unexpected"):
            load_hf_model_from_chronos(
                st,
                2,
                model_factory=lambda _c: _TiedModel(),
                use_empty_weights=False,
                strict=True,
            )
