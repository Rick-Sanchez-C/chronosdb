# Hugging Face Ecosystem Integration

`chronosdb.integrations.hf` provides native support for **`transformers.Trainer`**, **`accelerate`**, **`peft` (LoRA/QLoRA)**, **sharded `.safetensors` checkpoints**, and **Hugging Face Hub** uploads/loads.

Install the required extras:

```bash
uv sync --extra hf          # transformers, accelerate, huggingface_hub, torch, safetensors
uv sync --extra hf --extra peft   # adds peft support
```

---

## 1. `transformers.Trainer` (`ChronosTrainerCallback` & Resume)

`ChronosTrainerCallback` automatically detects whether the model is single-GPU/DDP or FSDP2 (`DTensor`), streams async checkpoints through ChronosDB, optionally records O(1) `CKSU` forensics at each save, and exports final sharded `.safetensors` on `on_train_end`:

```python
from transformers import Trainer, TrainingArguments
from chronosdb.integrations.hf import (
    ChronosTrainerCallback,
    resume_trainer_from_chronos,
)

cb = ChronosTrainerCallback(
    checkpoint_dir="/nvme/hf_runs/qwen_cpt",
    async_save=True,
    pinned_pool_bytes=512 * 1024 * 1024,
    log_forensics=True,
    save_rng=True,
    export_final_hf_dir="/nvme/hf_runs/final_model",
    max_shard_size="5GB",
    store_kwargs={"fast_ingest": True},
)

trainer = Trainer(
    model=model,
    args=TrainingArguments(output_dir="/nvme/hf_runs/logs", save_steps=100),
    train_dataset=dataset,
    callbacks=[cb],
)
trainer.train()

print("Forensics snapshots:", cb.forensics_history)
```

To resume training from the latest (or specific) ChronosDB step:

```python
trainer_state_dict = resume_trainer_from_chronos(
    "/nvme/hf_runs/qwen_cpt",
    model,
    optimizer=optimizer,
    lr_scheduler=lr_scheduler,
    step_id="latest",
    restore_rng=True,
)
```

---

## 2. Hugging Face `accelerate` (`ChronosAccelerateCheckpointer`)

A drop-in replacement for `Accelerator.save_state` / `load_state` supporting single/multi-model setups, optimizers, LR schedulers, custom stateful objects, RNG state, and FSDP2 `DTensor`s:

```python
from chronosdb.integrations.hf import ChronosAccelerateCheckpointer

with ChronosAccelerateCheckpointer(
    "/nvme/acc_ckpt",
    async_save=True,
    pinned_pool_bytes=256 * 1024 * 1024,
) as ckpt:
    ckpt.save_state(accelerator, step_id=step)
    # ... later or on restart ...
    ckpt.load_state(accelerator, step_id="latest", restore_rng=True)
```

---

## 3. PEFT / LoRA / QLoRA (`ChronosPeftCheckpointer`)

When fine-tuning with adapters, saving frozen base weights at every checkpoint wastes I/O and disk space. `ChronosPeftCheckpointer` persists **only trainable/adapter parameters** (`lora_A`, `lora_B`, `modules_to_save`, etc.), their optimizer moments, and `adapter_config.json`:

```python
from chronosdb.integrations.hf import ChronosPeftCheckpointer

with ChronosPeftCheckpointer("/nvme/peft_run", async_save=True) as peft_ckpt:
    peft_ckpt.save(step_id=50, model=peft_model, optimizer=optimizer, scheduler=scheduler)
    peft_ckpt.wait()

    # Export standard PEFT directory (adapter_model.safetensors + adapter_config.json)
    peft_ckpt.export_peft_adapter(step_id=50, out_dir="/nvme/peft_export")

    # Or resume adapter weights + optimizer state into a base+PEFT model
    peft_ckpt.load(peft_model, optimizer=optimizer, scheduler=scheduler, step_id="latest")
```

---

## 4. Sharded HF Checkpoints & Bounded-RAM Averaging

`chronosdb.integrations.hf` provides streaming helpers for full Hugging Face model directories (including auxiliary files like `config.json`, `tokenizer.json`, and `model.safetensors.index.json`):

```python
from chronosdb import SeriesStore
from chronosdb.integrations.hf import (
    average_steps_to_hf,
    export_hf_checkpoint,
    ingest_hf_checkpoint_dir,
)

with SeriesStore.create("/nvme/hf_archive.cdb") as store:
    # Zero-copy multi-shard ingestion (uses ingest_multi_file_ranges)
    ingest_hf_checkpoint_dir(store, step_id=100, model_dir="/models/qwen-step-100")
    ingest_hf_checkpoint_dir(store, step_id=200, model_dir="/models/qwen-step-200")

    # Export step 200 to sharded HF safetensors (<= 2GB per shard)
    export_hf_checkpoint(store, step_id=200, out_dir="/nvme/hf_out", max_shard_size="2GB")

    # Compute weighted float64 average across steps directly into sharded HF safetensors
    average_steps_to_hf(
        store,
        step_ids=[100, 200],
        weights=[0.3, 0.7],
        out_dir="/nvme/hf_averaged",
        max_shard_size="2GB",
    )
```

---

## 5. Direct Model Instantiation & Hugging Face Hub

Instantiate an empty/meta Hugging Face model from stored `config.json` and stream weights directly from ChronosDB, or publish any checkpoint step to the Hub:

```python
from chronosdb.integrations.hf import load_hf_model_from_chronos, push_step_to_hub

# Stream weights directly into an AutoModel / model_cls on CPU or GPU
model = load_hf_model_from_chronos(
    "/nvme/hf_archive.cdb",
    step_id="latest",
    use_empty_weights=True,
    device="cpu",
)

# Export to sharded safetensors in a temp dir and upload to HF Hub
push_step_to_hub(
    "/nvme/hf_archive.cdb",
    step_id="latest",
    repo_id="your-org/your-model",
    max_shard_size="5GB",
    private=True,
)
```

---

**Next:** [Python API Reference](Python-API-Reference) · [Benchmarks (GCP B1–B8)](Benchmarks)
