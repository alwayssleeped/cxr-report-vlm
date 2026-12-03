#!/usr/bin/env python3
"""Generate official LLaVA-Rad test reports with an Ark-Qwen baseline checkpoint."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.config import config as cfg
from models.ark_qwen_official_baseline import ArkQwenOfficialBaseline


DEFAULT_INSTRUCTION = "Describe the findings of the chest x-ray."


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-parquet", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--expected-records", type=int, default=2461)
    return parser.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    trainable_state = checkpoint.get("trainable_state_dict")
    if not trainable_state:
        raise RuntimeError(f"Missing trainable_state_dict in {path}")
    model.load_trainable_state_dict(trainable_state)
    return checkpoint


def load_completed(path):
    completed = set()
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    completed.add(str(json.loads(line)["id"]))
    return completed


def main():
    args = parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    frame = pd.read_parquet(args.test_parquet)
    frame = frame.loc[
        frame["generate_method"].astype(str).str.lower().eq("rule-based")
    ].reset_index(drop=True)
    if len(frame) != args.expected_records:
        raise RuntimeError(
            f"Expected {args.expected_records} rule-based reports, found {len(frame)}"
        )
    if frame["image_id"].duplicated().any():
        raise RuntimeError("Official rule-based test rows must have unique image_id values")
    missing = frame.loc[~frame["image_path"].map(os.path.isfile), "image_path"]
    if len(missing):
        raise FileNotFoundError(f"Missing {len(missing)} images; first={missing.iloc[0]}")

    frame["dataset_index"] = range(len(frame))
    shard = frame.iloc[args.shard_index :: args.num_shards].copy()
    if args.max_samples is not None:
        shard = shard.head(args.max_samples)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output_dir / f"predictions_part{args.shard_index}.jsonl"
    summary_path = args.output_dir / f"summary_part{args.shard_index}.json"
    manifest_path = args.output_dir / f"manifest_part{args.shard_index}.json"

    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.qwen_path, trust_remote_code=True, local_files_only=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = ArkQwenOfficialBaseline(
        ark_ckpt_path=cfg.ark_ckpt_path,
        qwen_path=cfg.qwen_path,
        num_visual_tokens=cfg.num_visual_tokens,
        adapter_input_dim=cfg.adapter_input_dim,
        adapter_hidden_dim=cfg.adapter_hidden_dim,
        qwen_hidden_dim=cfg.qwen_hidden_dim,
        ark_return_stage=cfg.ark_return_stage,
        perceiver_layers=cfg.perceiver_layers,
        perceiver_heads=cfg.perceiver_heads,
    )
    model.to(device)
    _ = model.qwen
    checkpoint = load_checkpoint(model, args.checkpoint)
    model.eval()
    model.qwen.config.use_cache = True
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    image_transform = transforms.Compose(
        [
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    manifest = {
        "test_parquet": str(args.test_parquet),
        "test_parquet_sha256": sha256(args.test_parquet),
        "filter": {"generate_method": "rule-based", "views": ["AP", "PA"]},
        "official_records": len(frame),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "shard_records": len(shard),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_global_step": checkpoint.get("global_step"),
        "checkpoint_validation_loss": checkpoint.get("loss"),
        "qwen_path": cfg.qwen_path,
        "ark_checkpoint": cfg.ark_ckpt_path,
        "prompt_source": "instruction column; no reason/indication added",
        "decoding": {
            "do_sample": False,
            "use_cache": True,
            "max_new_tokens": args.max_new_tokens,
            "batch_size": 1,
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    completed = load_completed(prediction_path)
    started = time.time()
    generated_this_run = 0
    with prediction_path.open("a", encoding="utf-8", buffering=1) as handle:
        for position, row in shard.iterrows():
            sample_id = str(row["sample_id"])
            if sample_id in completed:
                continue
            item_started = time.time()
            with Image.open(row["image_path"]) as image_handle:
                image = image_transform(image_handle.convert("RGB")).unsqueeze(0).to(device)
            instruction = str(row.get("instruction") or DEFAULT_INSTRUCTION).strip()
            instruction = instruction or DEFAULT_INSTRUCTION
            with torch.inference_mode(), torch.autocast(
                device_type="cuda", dtype=torch.bfloat16
            ):
                prediction = model.generate(
                    image,
                    [instruction],
                    tokenizer=tokenizer,
                    max_new_tokens=args.max_new_tokens,
                    clinical_guidance=False,
                    do_sample=False,
                    use_cache=True,
                )[0].strip()
            token_count = len(
                tokenizer(prediction, add_special_tokens=False)["input_ids"]
            )
            record = {
                "id": sample_id,
                "dataset_index": int(row["dataset_index"]),
                "subject_id": str(row["subject_id"]),
                "study_id": str(row["study_id"]),
                "image_id": str(row["image_id"]),
                "image_path": str(row["image_path"]),
                "view_position": str(row["view_position"]),
                "query": instruction,
                "reference": str(row["answer"]),
                "prediction": prediction,
                "generated_token_count": token_count,
                "reached_token_limit": token_count >= args.max_new_tokens,
                "elapsed_seconds": time.time() - item_started,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            generated_this_run += 1
            done = len(completed) + generated_this_run
            print(
                f"shard={args.shard_index} {done}/{len(shard)} "
                f"dataset_index={record['dataset_index']} "
                f"seconds={record['elapsed_seconds']:.2f}",
                flush=True,
            )

    records = []
    with prediction_path.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    summary = {
        "shard_index": args.shard_index,
        "records": len(records),
        "expected_records": len(shard),
        "complete": len(records) == len(shard),
        "empty_predictions": sum(not row["prediction"] for row in records),
        "token_limit_records": sum(row["reached_token_limit"] for row in records),
        "mean_generated_tokens": (
            sum(row["generated_token_count"] for row in records) / len(records)
            if records
            else None
        ),
        "generated_this_run": generated_this_run,
        "elapsed_seconds_this_run": time.time() - started,
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
