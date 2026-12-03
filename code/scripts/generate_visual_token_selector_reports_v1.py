#!/usr/bin/env python3
"""Generate reports for a visual-token-selector checkpoint on official validation data."""

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import config as cfg
from datasets.llavarad_official_dataset import OfficialLlavaRadDataset
from models.ark_qwen_visual_selector import ArkQwenVisualSelectorForCausalLM


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--selector-mode", choices=("none", "selector"), required=True)
    parser.add_argument("--val-parquet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0)
    parser.add_argument("--use-native-eos", action="store_true")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--visual-selector-max-bias", type=float, default=2.0)
    parser.add_argument("--visual-selector-rank", type=int, default=16)
    return parser.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repeated_sentence(text):
    sentences = [
        value.strip().lower()
        for value in re.split(r"(?<=[.!?])\s+|\n+", text)
        if value.strip()
    ]
    return len(sentences) != len(set(sentences))


def load_existing_records(records_path, selector_mode, dataset_size, decoding):
    if not records_path.exists():
        return []

    data = records_path.read_bytes()
    records = []
    rewrite = bool(data and not data.endswith(b"\n"))
    lines = data.splitlines()
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise RuntimeError(f"Blank record at line {line_number} in {records_path}")
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            if line_number != len(lines):
                raise RuntimeError(
                    f"Invalid record at line {line_number} in {records_path}"
                ) from error
            rewrite = True
            break
        expected_index = len(records)
        if record.get("dataset_index") != expected_index:
            raise RuntimeError(
                f"Non-contiguous dataset_index at line {line_number} in {records_path}"
            )
        if record.get("selector_mode") != selector_mode:
            raise RuntimeError(
                f"Selector mode mismatch at line {line_number} in {records_path}"
            )
        if any(record.get(key, default) != decoding.get(key, default) for key, default in (
            ("no_repeat_ngram_size", 0), ("use_native_eos", False),
        )):
            raise RuntimeError(f"Decoding configuration mismatch at line {line_number} in {records_path}")
        records.append(record)

    if len(records) > dataset_size:
        raise RuntimeError(
            f"Existing records exceed dataset size: {len(records)} > {dataset_size}"
        )
    if rewrite:
        temporary_path = records_path.with_name(
            f".{records_path.name}.resume.tmp.{os.getpid()}"
        )
        with temporary_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, records_path)
    return records


def main():
    args = parse_args()
    if args.no_repeat_ngram_size < 0:
        raise ValueError("--no-repeat-ngram-size must be nonnegative")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(cfg.qwen_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    dataset = OfficialLlavaRadDataset(
        args.val_parquet,
        tokenizer,
        stage="plain",
        image_size=768,
        max_text_length=768,
        max_samples=args.max_samples,
        sample_seed=args.seed,
    )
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
    ).to(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(checkpoint["trainable_state_dict"])
    model.eval()

    repetition_options = {}
    if args.no_repeat_ngram_size:
        repetition_options["no_repeat_ngram_size"] = args.no_repeat_ngram_size
    decoding = dict(repetition_options)
    if args.use_native_eos:
        decoding["use_native_eos"] = True
    eos_token_id = (
        model.qwen.generation_config.eos_token_id if args.use_native_eos else tokenizer.eos_token_id
    )
    if eos_token_id is None:
        raise ValueError("The selected EOS configuration is empty")
    eos_ids = [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)

    records_path = args.output_dir / "records.jsonl"
    records = load_existing_records(records_path, args.selector_mode, len(dataset), decoding)
    if records:
        print(
            f"Resuming generation from record {len(records)}/{len(dataset)}",
            flush=True,
        )
    write_mode = "a" if records else "w"
    with records_path.open(write_mode, encoding="utf-8") as handle:
        for index in range(len(records), len(dataset)):
            item = dataset[index]
            row = dataset.frame.iloc[index]
            image = item["image"].unsqueeze(0).to(device)
            with torch.inference_mode():
                visual_tokens, _ = model.encode_visual(image)
                embedding_weight = model.qwen.get_input_embeddings().weight
                visual_tokens = visual_tokens.to(
                    device=embedding_weight.device,
                    dtype=embedding_weight.dtype,
                )
                attention_mask = torch.ones(
                    visual_tokens.shape[:2],
                    dtype=torch.long,
                    device=visual_tokens.device,
                )
                output_ids = model.qwen.generate(
                    inputs_embeds=visual_tokens,
                    attention_mask=attention_mask,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=eos_token_id,
                    **repetition_options,
                )[0]
            token_ids = output_ids.detach().cpu().tolist()
            prediction = tokenizer.decode(token_ids, skip_special_tokens=True).strip()
            last_token_id = token_ids[-1] if token_ids else None
            eos_terminated = last_token_id in eos_ids
            record = {
                "dataset_index": index,
                "id": item["sample_id"],
                "subject_id": item["subject_id"],
                "study_id": item["study_id"],
                "image_id": item["image_id"],
                "image_path": item["image_path"],
                "reference": str(row["answer"]),
                "prediction": prediction,
                "selector_mode": args.selector_mode,
                **decoding,
                "last_token_id": last_token_id,
                "generated_tokens": len(token_ids),
                "eos_terminated": eos_terminated,
                "length_limited": len(token_ids) >= args.max_new_tokens and not eos_terminated,
                "empty_output": not bool(prediction),
                "repeated_sentence": repeated_sentence(prediction),
            }
            records.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    predictions = [
        {
            key: row[key]
            for key in (
                "dataset_index",
                "id",
                "subject_id",
                "study_id",
                "image_id",
                "image_path",
                "reference",
                "prediction",
            )
        }
        for row in records
    ]
    (args.output_dir / "predictions.json").write_text(
        json.dumps(predictions, ensure_ascii=False), encoding="utf-8"
    )
    lengths = [row["generated_tokens"] for row in records]
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "validation_parquet": str(args.val_parquet),
        "validation_parquet_sha256": sha256(args.val_parquet),
        "selector_mode": args.selector_mode,
        "input_format": "64 projected visual tokens only; no text prompt",
        "generation": {
            "do_sample": False,
            "use_cache": True,
            "max_new_tokens": args.max_new_tokens,
            "batch_size": 1,
            **decoding,
            "eos_token_ids": eos_ids,
        },
        "records": len(records),
        "nonempty_outputs": sum(not row["empty_output"] for row in records),
        "eos_terminated": sum(row["eos_terminated"] for row in records),
        "length_limited": sum(row["length_limited"] for row in records),
        "repeated_sentence_outputs": sum(row["repeated_sentence"] for row in records),
        "unique_exact_outputs": len({row["prediction"] for row in records}),
        "generated_tokens": {
            "min": min(lengths),
            "median": statistics.median(lengths),
            "mean": statistics.mean(lengths),
            "max": max(lengths),
        },
        "records_file": str(records_path),
        "predictions_file": str(args.output_dir / "predictions.json"),
    }
    (args.output_dir / "generation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
