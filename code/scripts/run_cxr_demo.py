#!/usr/bin/env python3
"""Run a small chest X-ray report comparison in the original research environment."""

import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parent
PAIR_FIELDS = ("dataset_index", "id", "subject_id", "study_id", "image_id", "reference")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-parquet", type=Path, required=True)
    parser.add_argument("--checkpoint-none", type=Path, required=True)
    comparison = parser.add_mutually_exclusive_group(required=True)
    comparison.add_argument("--checkpoint-selector", type=Path)
    comparison.add_argument("--no-repeat-ngram-size", type=int)
    comparison.add_argument("--use-native-eos", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True, help="A fresh directory")
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-chexbert", action="store_true")
    args = parser.parse_args()
    if args.max_samples < 1 or args.max_new_tokens < 1:
        parser.error("The sample and token limits must be positive")
    if args.no_repeat_ngram_size is not None and args.no_repeat_ngram_size < 2:
        parser.error("The comparison requires a repeat n-gram size of at least 2")
    inputs = [args.val_parquet, args.checkpoint_none]
    if args.checkpoint_selector is not None:
        if args.checkpoint_none.resolve() == args.checkpoint_selector.resolve():
            parser.error("Selector comparison requires two different checkpoints")
        inputs.append(args.checkpoint_selector)
    for path in inputs:
        if not path.is_file():
            parser.error(f"Input file missing: {path}")
    if args.output_dir.exists():
        parser.error("Use a fresh output directory to keep experiments separate")
    return args


def run_script(script, arguments, log_path):
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            [sys.executable, str(SCRIPTS / script), *map(str, arguments)],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise RuntimeError(f"{script} failed with exit code {result.returncode}. See {log_path}.")


def run_generation(args, name, checkpoint, selector_mode, decoding_flags):
    root = args.output_dir / name
    run_script(
        "generate_visual_token_selector_reports_v1.py",
        [
            "--checkpoint", checkpoint,
            "--selector-mode", selector_mode,
            "--val-parquet", args.val_parquet,
            "--output-dir", root,
            "--max-samples", args.max_samples,
            "--max-new-tokens", args.max_new_tokens,
            "--seed", args.seed,
            *decoding_flags,
        ],
        args.output_dir / f"generate_{name}.log",
    )
    with (root / "records.jsonl").open(encoding="utf-8") as records:
        return [json.loads(line) for line in records]


def repeat_fraction(text):
    words = re.findall(r"\b[\w]+\b", text.lower())
    phrases = list(zip(words, words[1:], words[2:], words[3:]))
    return (len(phrases) - len(set(phrases))) / len(phrases) if phrases else 0.0


def public_stats(rows):
    return {
        "eos": sum(row["eos_terminated"] for row in rows),
        "length_limited": sum(row["length_limited"] for row in rows),
        "empty": sum(row["empty_output"] for row in rows),
        "repeated_sentence": sum(row["repeated_sentence"] for row in rows),
        "median_tokens": statistics.median(row["generated_tokens"] for row in rows),
        "median_repeated_four_word_fraction": statistics.median(
            repeat_fraction(row["prediction"]) for row in rows
        ),
    }


def write_pairs(path, control, candidate):
    if not control or len(control) != len(candidate):
        raise RuntimeError("The two arms must contain the same nonzero number of reports")
    if len({row["id"] for row in control}) != len(control):
        raise RuntimeError("The report manifest must contain unique sample IDs")
    pairs = list(zip(control, candidate))
    for left, right in pairs:
        if any(left[field] != right[field] for field in PAIR_FIELDS):
            raise RuntimeError(f"Paired identity mismatch at row {left['dataset_index']}")
    with path.open("w", encoding="utf-8") as output:
        for index, (left, right) in enumerate(pairs, start=1):
            pair = {"example": index, "reference": left["reference"]}
            for name, row in (("control", left), ("candidate", right)):
                pair[name] = {
                    key: row[key]
                    for key in ("prediction", "eos_terminated", "length_limited", "generated_tokens", "last_token_id")
                }
                pair[name]["repeated_four_word_fraction"] = repeat_fraction(row["prediction"])
            output.write(json.dumps(pair, ensure_ascii=False) + "\n")


def read_clinical_labels(args, name, rows):
    root = args.output_dir / name
    labels_path = root / "chexbert_labels.json"
    run_script(
        "compute_report_metrics.py",
        [
            "--phase", "chexbert",
            "--predictions", root / "predictions.json",
            "--device", "cuda:0",
            "--world-size", 1,
            "--chexbert-output", labels_path,
        ],
        args.output_dir / f"chexbert_{name}.log",
    )
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    if [row["dataset_index"] for row in labels] != [row["dataset_index"] for row in rows]:
        raise RuntimeError(f"CheXbert label coverage or ordering differs for {name}")
    return labels


def add_clinical_stats(report, args, control, candidate):
    from sklearn.metrics import f1_score

    control_labels = read_clinical_labels(args, "control", control)
    candidate_labels = read_clinical_labels(args, "candidate", candidate)
    expected = [row["reference_labels"] for row in control_labels]
    if expected != [row["reference_labels"] for row in candidate_labels]:
        raise RuntimeError("CheXbert reference labels differ across arms")
    for name, labels in (("control", control_labels), ("candidate", candidate_labels)):
        predicted = [row["prediction_labels"] for row in labels]
        report[name]["chexbert_micro_f1"] = f1_score(
            expected, predicted, average="micro", zero_division=0
        )


def main():
    args = parse_args()
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    comparison = "selector"
    candidate_checkpoint = args.checkpoint_selector or args.checkpoint_none
    selector_mode = "selector" if args.checkpoint_selector is not None else "none"
    decoding_flags = []
    if args.use_native_eos:
        comparison = "native_eos"
        decoding_flags = ["--use-native-eos"]
    elif args.no_repeat_ngram_size is not None:
        comparison = "repetition_constraint"
        decoding_flags = ["--no-repeat-ngram-size", args.no_repeat_ngram_size]
    control = run_generation(args, "control", args.checkpoint_none, "none", [])
    candidate = run_generation(args, "candidate", candidate_checkpoint, selector_mode, decoding_flags)
    write_pairs(args.output_dir / "paired_reports.jsonl", control, candidate)
    report = {
        "comparison": comparison,
        "records_per_arm": len(control),
        "seed": args.seed,
        "max_samples": args.max_samples,
        "max_new_tokens": args.max_new_tokens,
        "candidate_no_repeat_ngram_size": args.no_repeat_ngram_size or 0,
        "control": public_stats(control),
        "candidate": public_stats(candidate),
    }
    for name in ("control", "candidate"):
        path = args.output_dir / name / "generation_summary.json"
        generation = json.loads(path.read_text(encoding="utf-8"))
        report[name]["checkpoint_sha256"] = generation["checkpoint_sha256"]
        report[name]["parquet_sha256"] = generation["validation_parquet_sha256"]
        report[name]["eos_token_ids"] = generation["generation"]["eos_token_ids"]
    if not args.skip_chexbert:
        add_clinical_stats(report, args, control, candidate)
    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    (args.output_dir / "comparison.json").write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
