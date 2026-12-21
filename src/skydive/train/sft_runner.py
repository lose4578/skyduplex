"""Two-pass calibrated SFT runner built on ms-swift / HF Trainer + Skydive 4-Hook Integration.

Supports:
- Primary Tier-A / Batch-0 ``Qwen/Qwen3.5-4B`` full-parameter SFT on 8x NVIDIA L20Y (80 GB VRAM,
  SM 8.9 Ada Lovelace, NV8 NVLink, BF16, FlashAttention-2 + ``fla`` Gated DeltaNet).
- Tier-B zero-rework ``Qwen/Qwen3.5-35B-A3B`` / ``Qwen/Qwen4-35B-A3B`` FP8 + mixed-layer LoRA +
  8-protocol-token embedding/lm_head grad mask + MoE router entropy monitor + CPU-pinned PLE.
- Two-pass calibrated workflow:
  - ``sft_v1``: 30-50% online random ``<think>`` drop (strictly exempting S3 interruption steps).
  - ``sft_v2``: random think-drop OFF, strictly initialized from clean official base checkpoint.
- Physical ``clean/`` vs ``research_only/`` isolation enforced at dataset/manifest load time.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from skydive.cache.packing import (
    MixedS3BatchSampler,
    PackedCacheDataset,
    ThinkDropTransform,
)
from skydive.cache.schema import (
    IMAGE_TOKEN_ID,
    VIDEO_TOKEN_ID,
    CacheShardReader,
    load_training_manifest,
)
from skydive.train.collator import SkydiveOfflineCollator
from skydive.train.swift_hooks import (
    SkydiveHooksBundle,
    WeightedLossOutput,
    attach_skydive_hooks,
    forward_with_offline_visual_hooks,
)

logger = logging.getLogger(__name__)

# Blueprint §6.2 default LoRA targets for 35B-A3B MoE (attention + Gated DeltaNet + shared expert)
MOE_LORA_DEFAULT_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkvz",
    "in_proj_ba",
    "out_proj",
    "shared_expert.gate_proj",
    "shared_expert.up_proj",
    "shared_expert.down_proj",
)


def _default_oss_ckpt_root() -> Path:
    return Path(os.environ.get("SKY_OSS_CKPT", "/oss/stellaredge-sz/ckpt/skydive"))


@dataclass
class SFTConfig:
    """Configuration for Skydive SFT (smoke, SFT-v1, SFT-v2, and Tier-B MoE LoRA)."""

    # Stage & lineage policy
    stage: Literal["smoke", "sft_v1", "sft_v2"] = "sft_v1"
    run_name: str = "skydive_batch0_4b_v1"
    model_path: str = field(default_factory=lambda: str(_default_oss_ckpt_root() / "models" / "Qwen3.5-4B"))
    output_dir: str = field(default_factory=lambda: str(_default_oss_ckpt_root() / "sft_v1" / "batch0_4b"))
    train_mode: Literal["full", "moe_lora"] = "full"
    allow_research_only: bool = True
    enforce_clean_base_for_v2: bool = True

    # Data inputs (either training_manifest OR explicit cache_dirs)
    training_manifest: str | None = None
    cache_dirs: list[str] = field(default_factory=list)
    expected_vit_model_id: str | None = None
    bucket_loss_scales: dict[str, float] = field(default_factory=dict)
    scenario_loss_scales: dict[str, float] = field(default_factory=dict)
    b2r_wait_weight_scale: float = 1.0
    b2r_say_open_weight_scale: float = 1.0
    data_fraction: float = 1.0

    # Packing & S3 mixed-batch policy
    max_seq_len: int = 16384
    forbid_pure_s3_bins: bool = True
    max_s3_fraction_per_bin: float = 0.50
    min_regular_per_batch: int = 1
    enforce_mixed_s3_batch: bool = True
    pad_token_id: int = 151643
    pad_to_multiple_of: int | None = 4

    # SFT-v1 think-drop (strictly 0.0 for sft_v2!)
    think_drop_prob: float = 0.40
    empty_think_token_ids: list[int] = field(default_factory=lambda: [271])

    # Optimization & schedule
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 2
    num_train_epochs: float = 3.0
    max_steps: int = -1
    learning_rate: float = 1.0e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"
    max_grad_norm: float = 1.0
    bf16: bool = True
    gradient_checkpointing: bool = True
    attn_implementation: str = "flash_attention_2"
    seed: int = 42

    # Logging & checkpointing
    logging_steps: int = 10
    save_steps: int = 200
    save_total_limit: int = 3
    dataloader_num_workers: int = 4

    # Hook 1-4 / Tier B MoE + Qwen4 PLE options
    drop_visual: bool = True
    drop_mtp: bool = True
    strict_4d_position_ids: bool = True
    pass_ple_input_ids: bool | None = None
    offload_ple_to_cpu_pinned: bool = False
    monitor_router_entropy: bool = False
    router_top_k: int = 8
    protocol_token_ids_for_grad_mask: list[int] | None = None
    lora_rank: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(default_factory=lambda: list(MOE_LORA_DEFAULT_TARGET_MODULES))

    # Framework backend ("ms_swift" preferred if installed, fallback "torch_ddp")
    trainer_backend: Literal["auto", "ms_swift", "torch_ddp"] = "auto"

    def validate(self) -> None:
        if self.stage == "sft_v2":
            if self.think_drop_prob != 0.0:
                raise ValueError(
                    f"SFT-v2 requires think_drop_prob == 0.0 (random think-drop OFF), "
                    f"got {self.think_drop_prob}"
                )
            if self.enforce_clean_base_for_v2:
                lowered = self.model_path.lower()
                if "sft_v1" in lowered or "sft-v1" in lowered:
                    raise ValueError(
                        f"SFT-v2 must start from a clean official base checkpoint, NOT an SFT-v1 "
                        f"checkpoint (got model_path={self.model_path!r})"
                    )
        elif self.stage == "sft_v1":
            if not (0.30 <= self.think_drop_prob <= 0.50):
                raise ValueError(
                    f"SFT-v1 think_drop_prob should be in [0.30, 0.50] per blueprint §6.1, "
                    f"got {self.think_drop_prob}"
                )
        if not self.training_manifest and not self.cache_dirs:
            raise ValueError("Either training_manifest or cache_dirs must be provided")
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {self.max_seq_len}")
        if self.per_device_train_batch_size <= 0:
            raise ValueError("per_device_train_batch_size must be >= 1")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be >= 1")
        if self.b2r_wait_weight_scale <= 0.0:
            raise ValueError(f"b2r_wait_weight_scale must be > 0, got {self.b2r_wait_weight_scale}")
        if self.b2r_say_open_weight_scale <= 0.0:
            raise ValueError(
                f"b2r_say_open_weight_scale must be > 0, got {self.b2r_say_open_weight_scale}"
            )

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: dict[str, Any] | None = None) -> "SFTConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if overrides:
            raw.update(overrides)
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        unknown = set(raw.keys()) - valid_fields
        if unknown:
            raise ValueError(f"Unknown SFTConfig fields in {path}: {sorted(unknown)}")
        return cls(**raw)


def resolve_cache_dirs_and_scales(cfg: SFTConfig) -> tuple[list[Path], dict[str, float]]:
    """Resolve physically validated cache dirs and per-bucket loss_weight_scale values."""
    dirs: list[Path] = []
    scales: dict[str, float] = {}
    if cfg.training_manifest:
        manifest = load_training_manifest(
            cfg.training_manifest, allow_research_only=cfg.allow_research_only
        )
        for entry in manifest.get("entries", []):
            dirs.append(Path(entry["cache_dir"]))
            sc = float(entry.get("loss_weight_scale", 1.0))
            if sc != 1.0:
                scales[str(entry["bucket"])] = sc
    for d in cfg.cache_dirs:
        dirs.append(Path(d))
    for k, v in (cfg.bucket_loss_scales or {}).items():
        scales[str(k)] = float(v)
    if not dirs:
        raise ValueError("Resolved zero cache directories from SFTConfig")
    return dirs, scales


def resolve_cache_dirs(cfg: SFTConfig) -> list[Path]:
    """Resolve and physically validate cache directories from config / training manifest."""
    dirs, _ = resolve_cache_dirs_and_scales(cfg)
    return dirs


def build_sft_dataset_and_dataloader(
    cfg: SFTConfig,
    *,
    rank: int = 0,
    world_size: int = 1,
    pad_align_id: int = 198,
    wait_token_id: int | None = None,
    say_start_token_id: int | None = None,
) -> tuple[PackedCacheDataset, MixedS3BatchSampler, SkydiveOfflineCollator, DataLoader]:
    """Build packed 16K dataset, S3-mixed batch sampler, offline collator, and DataLoader."""
    cache_dirs, bucket_loss_scales = resolve_cache_dirs_and_scales(cfg)
    reader = CacheShardReader(
        cache_dirs,
        allow_research_only=cfg.allow_research_only,
        expected_vit_model_id=cfg.expected_vit_model_id,
    )

    think_drop: ThinkDropTransform | None = None
    if cfg.stage == "sft_v1" and cfg.think_drop_prob > 0.0:
        think_drop = ThinkDropTransform(
            drop_prob=cfg.think_drop_prob,
            empty_think_token_ids=cfg.empty_think_token_ids,
            pad_align_id=pad_align_id,
            seed=cfg.seed,
        )

    dataset = PackedCacheDataset(
        reader,
        max_seq_len=cfg.max_seq_len,
        forbid_pure_s3_bins=cfg.forbid_pure_s3_bins,
        max_s3_fraction_per_bin=cfg.max_s3_fraction_per_bin,
        think_drop=think_drop,
        bucket_loss_scales=bucket_loss_scales,
        scenario_loss_scales=cfg.scenario_loss_scales,
        b2r_wait_weight_scale=cfg.b2r_wait_weight_scale,
        b2r_say_open_weight_scale=cfg.b2r_say_open_weight_scale,
        wait_token_id=wait_token_id,
        say_start_token_id=say_start_token_id,
        data_fraction=cfg.data_fraction,
        seed=cfg.seed,
        shuffle=True,
    )

    sampler = MixedS3BatchSampler(
        is_s3_flags=dataset.is_s3_flags,
        is_pure_s3_flags=dataset.is_pure_s3_flags,
        batch_size=cfg.per_device_train_batch_size,
        min_regular_per_batch=cfg.min_regular_per_batch,
        drop_last=False,
        seed=cfg.seed,
        num_replicas=world_size,
        rank=rank,
    )

    collator = SkydiveOfflineCollator(
        pad_token_id=cfg.pad_token_id,
        video_token_id=VIDEO_TOKEN_ID,
        image_token_id=IMAGE_TOKEN_ID,
        pad_to_multiple_of=cfg.pad_to_multiple_of,
        enforce_mixed_s3_batch=cfg.enforce_mixed_s3_batch,
    )

    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collator,
        num_workers=cfg.dataloader_num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return dataset, sampler, collator, loader


def prepare_model_with_hooks(
    model: nn.Module,
    cfg: SFTConfig,
    *,
    tokenizer: Any | None = None,
) -> tuple[nn.Module, SkydiveHooksBundle]:
    """Configure full-param or Tier-B MoE+LoRA mode and attach all 4 Skydive ms-swift hooks."""
    # Optional Tier-B MoE mixed-layer LoRA wrapping before hook attachment
    if cfg.train_mode == "moe_lora":
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=list(cfg.lora_target_modules),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)

    if cfg.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.gradient_checkpointing_enable()

    # Always bind the 8 Skydive protocol tokens onto tokenizer (zero vocab resize!) for ALL modes
    # (full and moe_lora) so saved checkpoints always carry <|say|>, <|act|>, <|wait|>, <|sleep|>, etc.
    grad_mask_ids = cfg.protocol_token_ids_for_grad_mask
    if tokenizer is not None:
        from skydive.protocol.tokens import bind_protocol_tokens

        vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 248320))
        bindings = bind_protocol_tokens(tokenizer, model_vocab_size=vocab_size)
        if grad_mask_ids is None and cfg.train_mode == "moe_lora":
            grad_mask_ids = list(bindings.protocol_token_ids)

    hooks = attach_skydive_hooks(
        model,
        drop_visual=cfg.drop_visual,
        drop_mtp=cfg.drop_mtp,
        strict_4d_position_ids=cfg.strict_4d_position_ids,
        protocol_token_ids_for_grad_mask=grad_mask_ids,
        monitor_router_entropy=cfg.monitor_router_entropy or (cfg.train_mode == "moe_lora"),
        router_top_k=cfg.router_top_k,
        offload_ple=cfg.offload_ple_to_cpu_pinned,
    )
    return model, hooks


def _build_swift_trainer_class() -> type:
    """Build a thin ms-swift SwiftTrainer (or HF Trainer fallback) subclass with Hooks 1-4."""
    try:
        from swift.trainers import Seq2SeqTrainer as BaseTrainer
    except Exception:
        from transformers import Trainer as BaseTrainer

    class SkydiveSwiftTrainer(BaseTrainer):
        """Thin ms-swift Trainer subclass applying Skydive Hooks 1-4 with zero backbone edits."""

        def __init__(
            self,
            *args: Any,
            skydive_cfg: SFTConfig,
            skydive_hooks: SkydiveHooksBundle,
            skydive_dataset: PackedCacheDataset,
            skydive_sampler: MixedS3BatchSampler,
            skydive_collator: SkydiveOfflineCollator,
            **kwargs: Any,
        ) -> None:
            self.skydive_cfg = skydive_cfg
            self.skydive_hooks = skydive_hooks
            self.skydive_dataset = skydive_dataset
            self.skydive_sampler = skydive_sampler
            self.skydive_collator = skydive_collator
            self._last_loss_details: WeightedLossOutput | None = None
            super().__init__(*args, **kwargs)

        def get_train_dataloader(self) -> DataLoader:
            return DataLoader(
                self.skydive_dataset,
                batch_sampler=self.skydive_sampler,
                collate_fn=self.skydive_collator,
                num_workers=self.skydive_cfg.dataloader_num_workers,
                pin_memory=torch.cuda.is_available(),
            )

        def compute_loss(
            self,
            model: nn.Module,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            outputs, loss_out = forward_with_offline_visual_hooks(
                model,
                inputs,
                position_hook=self.skydive_hooks.position_hook,
                video_token_id=VIDEO_TOKEN_ID,
                image_token_id=IMAGE_TOKEN_ID,
                pass_ple_input_ids=self.skydive_cfg.pass_ple_input_ids,
                return_loss_details=True,
            )
            assert isinstance(loss_out, WeightedLossOutput)
            self._last_loss_details = loss_out
            if return_outputs:
                return loss_out.loss, outputs
            return loss_out.loss

        def log(self, logs: dict[str, float], *args: Any, **kwargs: Any) -> None:
            if self._last_loss_details is not None:
                d = self._last_loss_details
                logs.setdefault("s3_fork_loss", round(d.s3_fork_loss_mean, 5))
                logs.setdefault("regular_loss", round(d.regular_loss_mean, 5))
                logs.setdefault("global_valid_tokens", d.global_valid_tokens)
            if self.skydive_hooks.router_monitor is not None:
                router_metrics = self.skydive_hooks.router_monitor.get_metrics()
                for k in (
                    "router/mean_entropy",
                    "router/mean_norm_entropy",
                    "router/max_expert_load_worst",
                    "router/collapse_alert_layers",
                ):
                    if k in router_metrics:
                        logs[k] = round(router_metrics[k], 5)
                self.skydive_hooks.router_monitor.reset()
            super().log(logs, *args, **kwargs)

    return SkydiveSwiftTrainer


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device=device, non_blocking=(device.type == "cuda"))
        else:
            out[k] = v
    return out


def run_torch_sft_loop(
    model: nn.Module,
    cfg: SFTConfig,
    *,
    dataset: PackedCacheDataset,
    sampler: MixedS3BatchSampler,
    collator: SkydiveOfflineCollator,
    hooks: SkydiveHooksBundle,
    tokenizer: Any | None = None,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Deterministic PyTorch DDP/single-GPU SFT loop executing Skydive Hooks 1-4 directly.

    Works on CPU (unit tests), single L20Y, and 8xL20Y ``torchrun`` DDP/FSDP2 without any
    framework magic that could silently clobber ``[4, B, L]`` ``position_ids`` or ``loss_weights``.
    """
    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))

    if device is None:
        dev = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    model = model.to(dev)
    if is_dist and dev.type == "cuda":
        from torch.nn.parallel import DistributedDataParallel as DDP

        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    use_fused = dev.type == "cuda"
    try:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            betas=(0.9, 0.95),
            fused=use_fused,
        )
    except TypeError:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            betas=(0.9, 0.95),
        )

    steps_per_epoch = max(1, math.ceil(len(sampler) / cfg.gradient_accumulation_steps))
    total_epochs = max(1, math.ceil(cfg.num_train_epochs))
    total_opt_steps = (
        cfg.max_steps
        if cfg.max_steps > 0
        else max(1, int(math.ceil(cfg.num_train_epochs * steps_per_epoch)))
    )
    warmup_steps = int(total_opt_steps * cfg.warmup_ratio)

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        if cfg.lr_scheduler_type == "constant":
            return 1.0
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    out_dir = Path(cfg.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "sft_config.json", "w", encoding="utf-8") as f:
            json.dump(asdict(cfg), f, indent=2)

    model.train()
    global_step = 0
    micro_step = 0
    total_tokens_seen = 0
    total_valid_tokens_seen = 0.0
    history: list[dict[str, Any]] = []
    t_start = time.time()

    amp_dtype = torch.bfloat16 if (cfg.bf16 and dev.type == "cuda") else torch.float32
    use_amp = cfg.bf16 and dev.type == "cuda"

    optimizer.zero_grad(set_to_none=True)
    accum_loss_val = 0.0
    accum_s3_loss = 0.0
    accum_reg_loss = 0.0
    accum_s3_cnt = 0
    accum_reg_cnt = 0

    for epoch in range(total_epochs):
        if epoch > 0:
            dataset.set_epoch(epoch)
            sampler.set_epoch(
                epoch,
                is_s3_flags=dataset.is_s3_flags,
                is_pure_s3_flags=dataset.is_pure_s3_flags,
            )

        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            collate_fn=collator,
            num_workers=cfg.dataloader_num_workers,
            pin_memory=(dev.type == "cuda"),
        )
        num_batches = len(loader)
        rem_batches = num_batches % cfg.gradient_accumulation_steps
        tail_start_idx = (num_batches - rem_batches) if rem_batches > 0 else num_batches
        accum_in_window = 0

        for b_idx, batch in enumerate(loader):
            if global_step >= total_opt_steps:
                break

            batch = _move_batch_to_device(batch, dev)
            micro_step += 1
            accum_in_window += 1
            window_size = rem_batches if (rem_batches > 0 and b_idx >= tail_start_idx) else cfg.gradient_accumulation_steps
            is_sync_step = (accum_in_window == window_size) or (b_idx == num_batches - 1)

            sync_ctx = (
                model.no_sync()
                if (is_dist and not is_sync_step and hasattr(model, "no_sync"))
                else torch.enable_grad()
            )
            with sync_ctx:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    _, loss_out = forward_with_offline_visual_hooks(
                        model,
                        batch,
                        position_hook=hooks.position_hook,
                        video_token_id=VIDEO_TOKEN_ID,
                        image_token_id=IMAGE_TOKEN_ID,
                        pass_ple_input_ids=cfg.pass_ple_input_ids,
                        return_loss_details=True,
                    )
                    assert isinstance(loss_out, WeightedLossOutput)
                    scaled_loss = loss_out.loss / float(window_size)
                scaled_loss.backward()

            accum_loss_val += float(loss_out.loss.detach().item()) / float(window_size)
            accum_s3_loss += loss_out.s3_fork_loss_mean * loss_out.s3_fork_token_count
            accum_reg_loss += loss_out.regular_loss_mean * loss_out.regular_token_count
            accum_s3_cnt += loss_out.s3_fork_token_count
            accum_reg_cnt += loss_out.regular_token_count
            total_tokens_seen += int(batch["input_ids"].numel()) * world_size
            total_valid_tokens_seen += loss_out.global_valid_tokens

            if is_sync_step:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm).item()
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_in_window = 0
                global_step += 1

                if rank == 0 and (global_step % cfg.logging_steps == 0 or global_step == 1 or global_step == total_opt_steps):
                    peak_mem_gb = (
                        round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2)
                        if dev.type == "cuda"
                        else 0.0
                    )
                    rec: dict[str, Any] = {
                        "step": global_step,
                        "epoch": round(epoch + (b_idx + 1) / max(1, num_batches), 4),
                        "loss": round(accum_loss_val, 6),
                        "lr": scheduler.get_last_lr()[0],
                        "grad_norm": round(grad_norm, 5),
                        "s3_fork_loss": round(accum_s3_loss / max(1, accum_s3_cnt), 5) if accum_s3_cnt > 0 else 0.0,
                        "regular_loss": round(accum_reg_loss / max(1, accum_reg_cnt), 5) if accum_reg_cnt > 0 else 0.0,
                        "tokens_seen": total_tokens_seen,
                        "valid_tokens_seen": int(total_valid_tokens_seen),
                        "peak_vram_gb": peak_mem_gb,
                        "position_ids_passthrough_calls": hooks.position_hook.passthrough_calls,
                        "last_position_ids_shape": hooks.position_hook.last_position_ids_shape,
                        "elapsed_s": round(time.time() - t_start, 2),
                    }
                    if hooks.router_monitor is not None:
                        rec["router"] = hooks.router_monitor.get_metrics()
                        hooks.router_monitor.reset()
                    history.append(rec)
                    logger.info("SFT step %d/%d: %s", global_step, total_opt_steps, json.dumps(rec))

                accum_loss_val = 0.0
                accum_s3_loss = 0.0
                accum_reg_loss = 0.0
                accum_s3_cnt = 0
                accum_reg_cnt = 0

                if cfg.save_steps > 0 and global_step % cfg.save_steps == 0:
                    if rank == 0:
                        _save_checkpoint(model, tokenizer, out_dir / f"checkpoint-{global_step}")
                    if is_dist:
                        dist.barrier()

        if global_step >= total_opt_steps:
            break

    if rank == 0:
        _save_checkpoint(model, tokenizer, out_dir / "final")
        metrics_path = out_dir / "train_metrics.jsonl"
        with open(metrics_path, "w", encoding="utf-8") as f:
            for row in history:
                f.write(json.dumps(row) + "\n")

    return {
        "run_name": cfg.run_name,
        "stage": cfg.stage,
        "global_step": global_step,
        "tokens_seen": total_tokens_seen,
        "valid_tokens_seen": int(total_valid_tokens_seen),
        "drop_report": hooks.drop_report,
        "position_ids_passthrough_calls": hooks.position_hook.passthrough_calls,
        "last_position_ids_shape": hooks.position_hook.last_position_ids_shape,
        "final_loss": history[-1]["loss"] if history else None,
        "history": history,
    }


def _save_checkpoint(model: nn.Module, tokenizer: Any | None, target_dir: Path) -> None:
    """Save checkpoint safely even when target_dir resides on fuse.ossfs2 (stages via local tmp)."""
    import shutil
    import tempfile

    target_dir.mkdir(parents=True, exist_ok=True)
    raw = model.module if hasattr(model, "module") else model

    scratch_base = os.environ.get("SCRATCH_DIR") or "/tmp"
    if not Path(scratch_base).is_dir():
        scratch_base = "/tmp"

    with tempfile.TemporaryDirectory(dir=scratch_base, prefix="skydive_ckpt_") as stage_str:
        stage_dir = Path(stage_str)
        if hasattr(raw, "save_pretrained"):
            raw.save_pretrained(str(stage_dir))
        else:
            torch.save(raw.state_dict(), stage_dir / "pytorch_model.bin")
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(stage_dir))

        # Sequential file copies work cleanly across fuse.ossfs2, NFS, and local filesystems
        for item in stage_dir.iterdir():
            dst = target_dir / item.name
            if item.is_file():
                shutil.copyfile(item, dst)
            elif item.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(item, dst)


def _is_ms_swift_available() -> bool:
    try:
        import swift.trainers  # noqa: F401

        return True
    except Exception:
        return False


def run_swift_trainer(
    model: nn.Module,
    cfg: SFTConfig,
    *,
    dataset: PackedCacheDataset,
    sampler: MixedS3BatchSampler,
    collator: SkydiveOfflineCollator,
    hooks: SkydiveHooksBundle,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Run training via ms-swift Seq2SeqTrainer / HF Trainer subclass with Hooks 1-4."""
    from transformers import TrainingArguments

    trainer_cls = _build_swift_trainer_class()
    try:
        from swift.trainers import Seq2SeqTrainingArguments as ArgsCls
    except Exception:
        ArgsCls = TrainingArguments

    training_args = ArgsCls(
        output_dir=cfg.output_dir,
        run_name=cfg.run_name,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=cfg.max_steps,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.lr_scheduler_type,
        max_grad_norm=cfg.max_grad_norm,
        bf16=cfg.bf16 and torch.cuda.is_available(),
        gradient_checkpointing=cfg.gradient_checkpointing,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps if cfg.save_steps > 0 else 10_000_000,
        save_total_limit=cfg.save_total_limit,
        dataloader_num_workers=cfg.dataloader_num_workers,
        seed=cfg.seed,
        remove_unused_columns=False,
        report_to="none",
    )
    trainer_kwargs: dict[str, Any] = dict(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        skydive_cfg=cfg,
        skydive_hooks=hooks,
        skydive_dataset=dataset,
        skydive_sampler=sampler,
        skydive_collator=collator,
    )
    import inspect

    init_params = inspect.signature(trainer_cls.__init__).parameters
    if "processing_class" in init_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = trainer_cls(**trainer_kwargs)
    train_result = trainer.train()
    out_final = Path(cfg.output_dir) / "final"
    if int(os.environ.get("RANK", "0")) == 0:
        _save_checkpoint(model, tokenizer, out_final)
    return {
        "run_name": cfg.run_name,
        "stage": cfg.stage,
        "trainer_backend": "ms_swift",
        "global_step": int(getattr(train_result, "global_step", 0)),
        "final_loss": float(getattr(train_result, "training_loss", 0.0)),
        "drop_report": hooks.drop_report,
        "position_ids_passthrough_calls": hooks.position_hook.passthrough_calls,
        "last_position_ids_shape": hooks.position_hook.last_position_ids_shape,
    }


def run_sft_from_config(cfg: SFTConfig) -> dict[str, Any]:
    """Load Qwen3.5 / Qwen4 model, bind 8 protocol tokens, attach Hooks 1-4, and execute SFT."""
    cfg.validate()
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=30))
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))

    if torch.cuda.is_available():
        # When pad_to_multiple_of is small (<2048), variable packed lengths cause cuDNN SDPA
        # to JIT-compile hundreds of dynamic-shape kernels and leak CUDA driver VRAM (Stage 0 G4 #133).
        # With coarse bucketed padding (>=2048, e.g. 4096 -> fixed 16384), cuDNN compiles <=2 kernels
        # and runs ~2.2x faster with zero driver OOM when paired with 0.92 memory fraction headroom.
        coarse_padded = cfg.pad_to_multiple_of is not None and cfg.pad_to_multiple_of >= 2048
        if not coarse_padded and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        if hasattr(torch.cuda, "set_per_process_memory_fraction"):
            torch.cuda.set_per_process_memory_fraction(0.92 if coarse_padded else 0.94)

    rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
    world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1

    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from skydive.protocol.tokens import bind_protocol_tokens

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is not None:
        cfg.pad_token_id = int(tokenizer.pad_token_id)

    model_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16 if cfg.bf16 else torch.float32,
        "trust_remote_code": True,
        "use_kernels": False,
    }
    if cfg.attn_implementation:
        attn_impl = cfg.attn_implementation
        if attn_impl == "flash_attention_2":
            try:
                import flash_attn  # noqa: F401
            except ImportError:
                logger.warning(
                    "flash_attn is not installed; falling back attn_implementation from "
                    "'flash_attention_2' to PyTorch built-in 'sdpa' (FlashAttention SDPA)."
                )
                attn_impl = "sdpa"
        model_kwargs["attn_implementation"] = attn_impl

    model = AutoModelForImageTextToText.from_pretrained(cfg.model_path, **model_kwargs)
    vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 248320))
    # Bind 8 protocol tokens onto tokenizer in ALL modes (full + moe_lora) with zero vocab resize!
    bindings = bind_protocol_tokens(tokenizer, model_vocab_size=vocab_size)
    model, hooks = prepare_model_with_hooks(model, cfg, tokenizer=tokenizer)
    dataset, sampler, collator, _ = build_sft_dataset_and_dataloader(
        cfg,
        rank=rank,
        world_size=world_size,
        pad_align_id=bindings.pad_align_id,
        wait_token_id=bindings.wait_id,
        say_start_token_id=bindings.say_start_id,
    )

    use_swift = False
    if cfg.trainer_backend == "ms_swift":
        if not _is_ms_swift_available():
            raise ImportError(
                "trainer_backend='ms_swift' was explicitly requested, but ms-swift is not installed"
            )
        use_swift = True
    elif cfg.trainer_backend == "auto":
        use_swift = _is_ms_swift_available()

    if rank == 0:
        logger.info(
            "Loaded %s (%s) | backend=%s | dropped=%s | packed_bins=%d | world_size=%d | bucket_valid_shares=%s | scenario_valid_shares=%s",
            cfg.model_path,
            cfg.stage,
            "ms_swift" if use_swift else "torch_ddp",
            hooks.drop_report,
            len(dataset),
            world_size,
            json.dumps(dataset.effective_bucket_valid_token_shares()),
            json.dumps(dataset.effective_scenario_valid_token_shares()),
        )

    if use_swift:
        summary = run_swift_trainer(
            model,
            cfg,
            dataset=dataset,
            sampler=sampler,
            collator=collator,
            hooks=hooks,
            tokenizer=tokenizer,
        )
    else:
        summary = run_torch_sft_loop(
            model,
            cfg,
            dataset=dataset,
            sampler=sampler,
            collator=collator,
            hooks=hooks,
            tokenizer=tokenizer,
        )
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return summary


def _parse_override_value(raw: str) -> Any:
    try:
        return yaml.safe_load(raw)
    except Exception:
        return raw


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Skydive Full-Duplex Offline-ViT SFT Runner")
    parser.add_argument("--config", required=True, help="Path to SFT YAML config")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Override config field as key=value (repeatable)",
    )
    args = parser.parse_args(argv)

    overrides: dict[str, Any] = {}
    for item in args.override:
        if "=" not in item:
            raise ValueError(f"Invalid --override {item!r}; expected key=value")
        k, v = item.split("=", 1)
        overrides[k.strip()] = _parse_override_value(v.strip())

    cfg = SFTConfig.from_yaml(args.config, overrides=overrides)
    summary = run_sft_from_config(cfg)
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
