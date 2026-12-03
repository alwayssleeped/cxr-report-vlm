#!/usr/bin/env python3
"""Controlled training for Qwen visual-token selection."""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import Config
from datasets.llavarad_official_dataset import OfficialLlavaRadDataset
from models.ark_qwen_visual_selector import ArkQwenVisualSelectorForCausalLM


@dataclass
class RunConfig:
    selector_mode: str
    run_kind: str
    train_csv: str
    dev_csv: str
    m0_checkpoint: str
    output_dir: str
    seed: int
    max_length: int
    micro_batch_size: int
    gradient_accumulation_steps: int
    bridge_learning_rate: float
    selector_learning_rate: float
    weight_decay: float
    warmup_ratio: float
    max_grad_norm: float
    max_steps: int | None
    save_steps: int
    log_steps: int
    num_workers: int
    val_max_batches: int | None
    visual_selector_max_bias: float
    visual_selector_rank: int
    max_train_samples: int | None
    max_dev_samples: int | None


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selector-mode", choices=["none", "selector"], required=True)
    parser.add_argument("--run-kind", choices=["smoke", "formal"], required=True)
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--dev-csv", required=True)
    parser.add_argument("--m0-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--seed", type=int, default=20261013)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--bridge-learning-rate", type=float, default=1e-5)
    parser.add_argument("--selector-learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--log-steps", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--val-max-batches", type=int)
    parser.add_argument("--visual-selector-max-bias", type=float, default=2.0)
    parser.add_argument("--visual-selector-rank", type=int, default=16)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-dev-samples", type=int)
    return parser.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ReportDataset(OfficialLlavaRadDataset):
    def __init__(
        self,
        parquet_path,
        tokenizer,
        max_length,
        image_size=768,
        max_samples=None,
        sample_seed=42,
    ):
        super().__init__(
            parquet_path=parquet_path,
            tokenizer=tokenizer,
            stage="plain",
            image_size=image_size,
            max_text_length=max_length,
            max_samples=max_samples,
            sample_seed=sample_seed,
        )

    def __getitem__(self, index):
        item = super().__getitem__(index)
        item["pixel_values"] = item.pop("image")
        return item


def collate(batch):
    pad_token_id = batch[0]["input_ids"].new_tensor(0).item()
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
        "input_ids": pad_sequence(
            [item["input_ids"] for item in batch],
            batch_first=True,
            padding_value=pad_token_id,
        ),
        "attention_mask": pad_sequence(
            [item["attention_mask"] for item in batch],
            batch_first=True,
            padding_value=0,
        ),
        "labels": pad_sequence(
            [item["labels"] for item in batch],
            batch_first=True,
            padding_value=-100,
        ),
        "subject_id": [item["subject_id"] for item in batch],
        "study_id": [item["study_id"] for item in batch],
        "image_path": [item["image_path"] for item in batch],
    }


def make_collate(pad_token_id):
    def collate_with_pad(batch):
        result = collate(batch)
        result["input_ids"][result["attention_mask"] == 0] = pad_token_id
        return result

    return collate_with_pad


def build_model(args, device):
    cfg = Config()
    model = ArkQwenVisualSelectorForCausalLM(
        ark_ckpt_path=cfg.ark_ckpt_path,
        qwen_path=cfg.qwen_path,
        num_visual_tokens=cfg.num_visual_tokens,
        adapter_input_dim=cfg.adapter_input_dim,
        adapter_hidden_dim=cfg.adapter_hidden_dim,
        qwen_hidden_dim=cfg.qwen_hidden_dim,
        ark_return_stage=cfg.ark_return_stage,
        perceiver_layers=cfg.perceiver_layers,
        perceiver_heads=cfg.perceiver_heads,
        visual_selector_mode=args.selector_mode,
        visual_selector_max_bias=args.visual_selector_max_bias,
        visual_selector_rank=args.visual_selector_rank,
    )
    model.to(device)
    checkpoint = torch.load(args.m0_checkpoint, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(checkpoint.get("trainable_state_dict", checkpoint))
    _ = model.qwen

    for parameter in model.parameters():
        parameter.requires_grad = False
    for _, parameter in model.bridge_named_parameters():
        parameter.requires_grad = True
    for _, parameter in model.visual_selector_named_parameters():
        parameter.requires_grad = True
    model.clinical_head.eval()
    model.train()
    return model


def build_optimizer(model, args):
    bridge = [
        parameter
        for _, parameter in model.bridge_named_parameters()
        if parameter.requires_grad
    ]
    selector = [
        parameter
        for _, parameter in model.visual_selector_named_parameters()
        if parameter.requires_grad
    ]
    groups = [
        {
            "params": bridge,
            "lr": args.bridge_learning_rate,
            "weight_decay": args.weight_decay,
            "name": "bridge",
        }
    ]
    if selector:
        groups.append(
            {
                "params": selector,
                "lr": args.selector_learning_rate,
                "weight_decay": 0.0,
                "name": "visual_selector",
            }
        )
    return torch.optim.AdamW(groups)


def move_batch(batch, device):
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def atomic_save(payload, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def save_checkpoint(path, model, optimizer, scheduler, config, global_step, micro_step):
    atomic_save(
        {
            "experiment": "visual_token_selector_v2",
            "selector_mode": config.selector_mode,
            "global_step": global_step,
            "next_micro_step": micro_step,
            "trainable_state_dict": model.trainable_state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "rng_state": rng_state(),
            "config": asdict(config),
        },
        path,
    )


@torch.no_grad()
def validate(model, loader, device, max_batches=None):
    model.eval()
    weighted_loss = 0.0
    supervised_tokens = 0
    batches = 0
    for batch in loader:
        if max_batches is not None and batches >= max_batches:
            break
        batch = move_batch(batch, device)
        outputs = model(
            pixel_values=batch["pixel_values"],
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            clinical_loss_weight=0.0,
        )
        token_count = int(batch["labels"].ne(-100).sum().item())
        weighted_loss += float(outputs.loss.item()) * token_count
        supervised_tokens += token_count
        batches += 1
    model.train()
    return {
        "loss": weighted_loss / max(supervised_tokens, 1),
        "ppl": math.exp(min(weighted_loss / max(supervised_tokens, 1), 20.0)),
        "batches": batches,
        "supervised_tokens": supervised_tokens,
    }


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and args.resume is None:
        raise RuntimeError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda:0")
    cfg = Config()
    tokenizer = AutoTokenizer.from_pretrained(cfg.qwen_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = ReportDataset(
        args.train_csv,
        tokenizer,
        args.max_length,
        max_samples=args.max_train_samples,
        sample_seed=args.seed,
    )
    dev_dataset = ReportDataset(
        args.dev_csv,
        tokenizer,
        args.max_length,
        max_samples=args.max_dev_samples,
        sample_seed=args.seed,
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader_kwargs = {
        "batch_size": args.micro_batch_size,
        "num_workers": args.num_workers,
        "pin_memory": True,
        "persistent_workers": args.num_workers > 0,
        "collate_fn": make_collate(tokenizer.pad_token_id),
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **loader_kwargs,
    )
    dev_loader = DataLoader(dev_dataset, shuffle=False, **loader_kwargs)

    full_steps = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    total_steps = min(full_steps, args.max_steps) if args.max_steps else full_steps
    if total_steps <= 0:
        raise ValueError("No optimizer steps requested")

    run_config = RunConfig(
        selector_mode=args.selector_mode,
        run_kind=args.run_kind,
        train_csv=args.train_csv,
        dev_csv=args.dev_csv,
        m0_checkpoint=args.m0_checkpoint,
        output_dir=str(output_dir),
        seed=args.seed,
        max_length=args.max_length,
        micro_batch_size=args.micro_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        bridge_learning_rate=args.bridge_learning_rate,
        selector_learning_rate=args.selector_learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        max_steps=args.max_steps,
        save_steps=args.save_steps,
        log_steps=args.log_steps,
        num_workers=args.num_workers,
        val_max_batches=args.val_max_batches,
        visual_selector_max_bias=args.visual_selector_max_bias,
        visual_selector_rank=args.visual_selector_rank,
        max_train_samples=args.max_train_samples,
        max_dev_samples=args.max_dev_samples,
    )

    model = build_model(args, device)
    optimizer = build_optimizer(model, args)
    warmup_steps = int(round(total_steps * args.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    trainable = {
        name: int(parameter.numel())
        for name, parameter in model.experiment_named_parameters()
        if parameter.requires_grad
    }
    forbidden = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and not (
            name.startswith("region_adapter.")
            or name.startswith("spatial_position.")
            or name.startswith("perceiver.")
            or name.startswith("vision_projector.")
            or "visual_selector_" in name
        )
    ]
    if forbidden:
        raise RuntimeError(f"Unexpected trainable parameters: {forbidden}")

    manifest = {
        "experiment": "visual_token_selector_v2",
        "config": asdict(run_config),
        "train_rows": len(train_dataset),
        "dev_rows": len(dev_dataset),
        "full_optimizer_steps": full_steps,
        "planned_optimizer_steps": total_steps,
        "effective_batch_size": args.micro_batch_size * args.gradient_accumulation_steps,
        "warmup_steps": warmup_steps,
        "trainable_parameter_count": int(sum(trainable.values())),
        "selector_parameter_count": int(
            sum(value for name, value in trainable.items() if "visual_selector_" in name)
        ),
        "trainable_parameters": trainable,
        "hashes": {
            "train_csv": sha256(args.train_csv),
            "dev_csv": sha256(args.dev_csv),
            "m0_checkpoint": sha256(args.m0_checkpoint),
            "trainer": sha256(__file__),
        },
        "clinical_loss_weight": 0.0,
        "qwen_base_trainable": False,
        "clinical_head_trainable": False,
        "training_stage": "plain",
        "data_source": "official MIMIC-CXR train/validate parquet",
        "attention_backend": "custom eager for control and selector groups",
        "visual_mass_constraint": "per-head/query visual log-sum-exp preserved",
        "independent_visual_batch": True,
        "batch_invariance_mitigation": (
            "visual encoder and bridge run per sample, then visual tokens are concatenated"
        ),
    }
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)

    global_step = 0
    start_micro_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint["selector_mode"] != args.selector_mode:
            raise ValueError("Resume selector mode mismatch")
        model.load_trainable_state_dict(checkpoint["trainable_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        global_step = int(checkpoint["global_step"])
        start_micro_step = int(checkpoint["next_micro_step"])
        restore_rng(checkpoint["rng_state"])

    optimizer.zero_grad(set_to_none=True)
    metrics_path = output_dir / "train_metrics.jsonl"
    started = time.time()
    accumulation_count = 0
    accumulation_loss = 0.0
    last_completed_micro_step = start_micro_step

    for micro_step, batch in enumerate(train_loader):
        if micro_step < start_micro_step:
            continue
        if global_step >= total_steps:
            break
        batch = move_batch(batch, device)
        outputs = model(
            pixel_values=batch["pixel_values"],
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            clinical_loss_weight=0.0,
        )
        if not torch.isfinite(outputs.loss):
            raise FloatingPointError(f"Non-finite loss at micro step {micro_step}")
        (outputs.loss / args.gradient_accumulation_steps).backward()
        accumulation_count += 1
        accumulation_loss += float(outputs.loss.item())
        last_completed_micro_step = micro_step + 1

        end_of_loader = micro_step + 1 == len(train_loader)
        should_step = accumulation_count == args.gradient_accumulation_steps or end_of_loader
        if not should_step:
            continue

        if accumulation_count < args.gradient_accumulation_steps:
            correction = args.gradient_accumulation_steps / accumulation_count
            for parameter in model.experiment_parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(correction)

        gradient_norm = torch.nn.utils.clip_grad_norm_(
            list(model.experiment_parameters()),
            args.max_grad_norm,
        )
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError(f"Non-finite gradient norm at step {global_step + 1}")
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1

        row = {
            "global_step": global_step,
            "micro_step": last_completed_micro_step,
            "loss": accumulation_loss / accumulation_count,
            "gradient_norm": float(gradient_norm.item()),
            "learning_rates": [float(group["lr"]) for group in optimizer.param_groups],
            "elapsed_seconds": time.time() - started,
            "selector_statistics": model.selector_statistics(),
        }
        append_jsonl(metrics_path, row)
        if global_step == 1 or global_step % args.log_steps == 0:
            print(json.dumps(row, ensure_ascii=False), flush=True)

        accumulation_count = 0
        accumulation_loss = 0.0
        if global_step % args.save_steps == 0 or global_step == total_steps:
            save_checkpoint(
                output_dir / f"checkpoint_step{global_step}.pt",
                model,
                optimizer,
                scheduler,
                run_config,
                global_step,
                last_completed_micro_step,
            )

    if global_step != total_steps:
        raise RuntimeError(f"Training stopped at {global_step}, expected {total_steps}")

    validation = validate(model, dev_loader, device, args.val_max_batches)
    summary = {
        "global_step": global_step,
        "train_micro_steps": last_completed_micro_step,
        "elapsed_seconds": time.time() - started,
        "validation": validation,
        "selector_statistics": model.selector_statistics(),
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        "status": "complete",
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
