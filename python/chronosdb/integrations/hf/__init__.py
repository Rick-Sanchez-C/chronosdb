"""Hugging Face Ecosystem (`safetensors`, `transformers`, `accelerate`, `peft`, `huggingface_hub`) integrations."""

from __future__ import annotations

from .accelerate import ChronosAccelerateCheckpointer
from .hub import load_hf_model_from_chronos, push_step_to_hub
from .peft import ChronosPeftCheckpointer
from .safetensors_sharded import (
    HF_FILE_RECORD_PREFIX,
    HF_INDEX_METADATA_KEY,
    HF_METADATA_RECORD_KEY,
    average_steps_to_hf,
    export_hf_checkpoint,
    ingest_hf_checkpoint_dir,
    parse_max_shard_size,
)
from .trainer import ChronosTrainerCallback, resume_trainer_from_chronos

__all__ = [
    "ChronosAccelerateCheckpointer",
    "ChronosPeftCheckpointer",
    "ChronosTrainerCallback",
    "HF_FILE_RECORD_PREFIX",
    "HF_INDEX_METADATA_KEY",
    "HF_METADATA_RECORD_KEY",
    "average_steps_to_hf",
    "export_hf_checkpoint",
    "ingest_hf_checkpoint_dir",
    "load_hf_model_from_chronos",
    "parse_max_shard_size",
    "push_step_to_hub",
    "resume_trainer_from_chronos",
]
