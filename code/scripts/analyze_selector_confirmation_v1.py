#!/usr/bin/env python3
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


LABELS = [
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
    "No Finding",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261023)
    return parser.parse_args()


def load_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def indexed(rows):
    result = {int(row["dataset_index"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate dataset_index")
    return result


def f1(tp, fp, fn):
    denominator = 2.0 * tp + fp + fn
    return np.divide(
        2.0 * tp,
        denominator,
        out=np.zeros_like(denominator, dtype=np.float64),
        where=denominator != 0,
    )


def interval(values):
    return [float(value) for value in np.percentile(values, [2.5, 97.5])]


def holm_adjust(p_values):
    values = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = running
    return adjusted.tolist()


def contribution(reference, prediction):
    return (
        ((reference == 1) & (prediction == 1)).astype(np.int32),
        ((reference == 0) & (prediction == 1)).astype(np.int32),
        ((reference == 1) & (prediction == 0)).astype(np.int32),
    )


def aggregate(values, group, groups):
    result = np.zeros((groups, values.shape[1]), dtype=np.int64)
    np.add.at(result, group, values)
    return result


def score_from_counts(parts):
    per_label = f1(*parts)
    micro = float(f1(*(part.sum() for part in parts)))
    return micro, float(per_label.mean()), per_label


def generation_summary(rows):
    predictions = [row["prediction"] for row in rows]
    frequencies = Counter(predictions)
    return {
        "records": len(rows),
        "nonempty": sum(not row.get("empty_output", False) for row in rows),
        "eos_terminated": sum(row.get("eos_terminated", False) for row in rows),
        "length_limited": sum(row.get("length_limited", False) for row in rows),
        "repeated_sentence": sum(row.get("repeated_sentence", False) for row in rows),
        "unique_exact_outputs": len(frequencies),
        "most_common_exact_output_counts": [count for _, count in frequencies.most_common(10)],
        "mean_generated_tokens": float(np.mean([row["generated_tokens"] for row in rows])),
    }


def main():
    args = parse_args()
    root = args.metrics_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    control_generation = indexed(load_jsonl(root / "none/generation/records.jsonl"))
    selector_generation = indexed(load_jsonl(root / "selector/generation/records.jsonl"))
    control_chex = indexed(load_json(root / "none/metrics/chexbert_part0.json"))
    selector_chex = indexed(load_json(root / "selector/metrics/chexbert_part0.json"))
    control_radgraph = indexed(load_jsonl(root / "none/metrics/radgraph_part0.jsonl"))
    selector_radgraph = indexed(load_jsonl(root / "selector/metrics/radgraph_part0.jsonl"))
    index_set = set(control_generation)
    for rows in (selector_generation, control_chex, selector_chex, control_radgraph, selector_radgraph):
        if set(rows) != index_set:
            raise ValueError("paired files have mismatched dataset_index values")
    indices = sorted(index_set)
    control_rows = [control_generation[index] for index in indices]
    selector_rows = [selector_generation[index] for index in indices]
    for control_row, selector_row in zip(control_rows, selector_rows):
        if control_row["id"] != selector_row["id"]:
            raise ValueError("paired IDs differ")
        if control_row["reference"] != selector_row["reference"]:
            raise ValueError("paired references differ")

    subjects = sorted({str(row["subject_id"]) for row in control_rows})
    subject_position = {subject: position for position, subject in enumerate(subjects)}
    group = np.asarray([subject_position[str(row["subject_id"])] for row in control_rows], dtype=np.int32)
    group_sizes = np.bincount(group, minlength=len(subjects)).astype(np.int64)
    reference = np.asarray([control_chex[index]["reference_labels"] for index in indices], dtype=np.int8)
    selector_reference = np.asarray([selector_chex[index]["reference_labels"] for index in indices], dtype=np.int8)
    if not np.array_equal(reference, selector_reference):
        raise ValueError("CheXbert references differ")
    control_prediction = np.asarray(
        [control_chex[index]["prediction_labels"] for index in indices], dtype=np.int8
    )
    selector_prediction = np.asarray(
        [selector_chex[index]["prediction_labels"] for index in indices], dtype=np.int8
    )
    control_parts = [aggregate(values, group, len(subjects)) for values in contribution(reference, control_prediction)]
    selector_parts = [aggregate(values, group, len(subjects)) for values in contribution(reference, selector_prediction)]
    control_totals = [part.sum(axis=0) for part in control_parts]
    selector_totals = [part.sum(axis=0) for part in selector_parts]
    control_micro, control_macro, control_labels = score_from_counts(control_totals)
    selector_micro, selector_macro, selector_labels = score_from_counts(selector_totals)

    radgraph_metrics = ("simple", "partial", "complete")
    radgraph_subject_delta = {}
    radgraph_point_delta = {}
    for metric in radgraph_metrics:
        row_delta = np.asarray(
            [selector_radgraph[index][metric] - control_radgraph[index][metric] for index in indices],
            dtype=np.float64,
        )
        values = np.zeros(len(subjects), dtype=np.float64)
        np.add.at(values, group, row_delta)
        radgraph_subject_delta[metric] = values
        radgraph_point_delta[metric] = float(row_delta.mean())

    rng = np.random.default_rng(args.seed)
    micro_bootstrap = np.empty(args.bootstrap, dtype=np.float64)
    macro_bootstrap = np.empty(args.bootstrap, dtype=np.float64)
    label_bootstrap = np.empty((args.bootstrap, len(LABELS)), dtype=np.float64)
    radgraph_bootstrap = {
        metric: np.empty(args.bootstrap, dtype=np.float64) for metric in radgraph_metrics
    }
    chunk_size = 128
    for start in range(0, args.bootstrap, chunk_size):
        size = min(chunk_size, args.bootstrap - start)
        sampled = rng.integers(0, len(subjects), size=(size, len(subjects)))
        control_counts = [part[sampled].sum(axis=1) for part in control_parts]
        selector_counts = [part[sampled].sum(axis=1) for part in selector_parts]
        label_delta = f1(*selector_counts) - f1(*control_counts)
        label_bootstrap[start : start + size] = label_delta
        macro_bootstrap[start : start + size] = label_delta.mean(axis=1)
        micro_bootstrap[start : start + size] = f1(
            *(part.sum(axis=1) for part in selector_counts)
        ) - f1(*(part.sum(axis=1) for part in control_counts))
        sampled_records = group_sizes[sampled].sum(axis=1)
        for metric in radgraph_metrics:
            radgraph_bootstrap[metric][start : start + size] = (
                radgraph_subject_delta[metric][sampled].sum(axis=1) / sampled_records
            )

    part_delta = [selector_parts[position] - control_parts[position] for position in range(3)]
    null_micro = np.empty(args.permutations, dtype=np.float64)
    null_macro = np.empty(args.permutations, dtype=np.float64)
    null_labels = np.empty((args.permutations, len(LABELS)), dtype=np.float64)
    for start in range(0, args.permutations, 256):
        size = min(256, args.permutations - start)
        swaps = rng.integers(0, 2, size=(size, len(subjects)), dtype=np.int32)
        shift = [swaps @ values for values in part_delta]
        perm_control = [control_totals[position] + shift[position] for position in range(3)]
        perm_selector = [selector_totals[position] - shift[position] for position in range(3)]
        label_delta = f1(*perm_selector) - f1(*perm_control)
        null_labels[start : start + size] = label_delta
        null_macro[start : start + size] = label_delta.mean(axis=1)
        null_micro[start : start + size] = f1(
            *(part.sum(axis=1) for part in perm_selector)
        ) - f1(*(part.sum(axis=1) for part in perm_control))

    observed_micro = selector_micro - control_micro
    observed_macro = selector_macro - control_macro
    observed_labels = selector_labels - control_labels
    permutation_micro_p = float(
        (1 + np.sum(np.abs(null_micro) >= abs(observed_micro))) / (args.permutations + 1)
    )
    permutation_macro_p = float(
        (1 + np.sum(np.abs(null_macro) >= abs(observed_macro))) / (args.permutations + 1)
    )
    label_p = [
        float(
            (1 + np.sum(np.abs(null_labels[:, position]) >= abs(observed_labels[position])))
            / (args.permutations + 1)
        )
        for position in range(len(LABELS))
    ]
    label_q = holm_adjust(label_p)

    report = {
        "analysis_unit": "patient-level paired; all studies from a sampled or swapped patient move together",
        "records": len(indices),
        "patients": len(subjects),
        "bootstrap_replicates": args.bootstrap,
        "permutations": args.permutations,
        "seed": args.seed,
        "primary": {
            "metric": "CheXbert Micro F1",
            "control": control_micro,
            "selector": selector_micro,
            "delta": observed_micro,
            "delta_ci95": interval(micro_bootstrap),
            "patient_permutation_p": permutation_micro_p,
        },
        "secondary": {
            "chexbert_macro": {
                "control": control_macro,
                "selector": selector_macro,
                "delta": observed_macro,
                "delta_ci95": interval(macro_bootstrap),
                "patient_permutation_p": permutation_macro_p,
            },
            **{
                f"radgraph_{metric}": {
                    "delta": radgraph_point_delta[metric],
                    "delta_ci95": interval(radgraph_bootstrap[metric]),
                }
                for metric in radgraph_metrics
            },
        },
        "per_label": [
            {
                "label": label,
                "control_f1": float(control_labels[position]),
                "selector_f1": float(selector_labels[position]),
                "delta": float(observed_labels[position]),
                "delta_ci95": interval(label_bootstrap[:, position]),
                "patient_permutation_p": label_p[position],
                "holm_q": label_q[position],
            }
            for position, label in enumerate(LABELS)
        ],
        "generation": {
            "control": generation_summary(control_rows),
            "selector": generation_summary(selector_rows),
        },
    }
    output_json = output_dir / "patient_level_confirmation.json"
    output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    primary = report["primary"]
    macro = report["secondary"]["chexbert_macro"]
    lines = [
        "# Selector Independent Confirmation",
        "",
        f"- Records: {report['records']}; patients: {report['patients']}.",
        "- Resampling and paired swaps use patients as clusters; all studies remain together.",
        f"- CheXbert Micro F1: {primary['control']:.4f} → {primary['selector']:.4f}; delta {primary['delta']:.4f}; 95% CI [{primary['delta_ci95'][0]:.4f}, {primary['delta_ci95'][1]:.4f}]; patient permutation p={primary['patient_permutation_p']:.4g}.",
        f"- CheXbert Macro F1: {macro['control']:.4f} → {macro['selector']:.4f}; delta {macro['delta']:.4f}; 95% CI [{macro['delta_ci95'][0]:.4f}, {macro['delta_ci95'][1]:.4f}]; patient permutation p={macro['patient_permutation_p']:.4g}.",
        "- Per-label p-values use Holm correction across 14 labels.",
    ]
    for metric in radgraph_metrics:
        row = report["secondary"][f"radgraph_{metric}"]
        lines.append(
            f"- RadGraph {metric}: delta {row['delta']:.4f}; 95% CI [{row['delta_ci95'][0]:.4f}, {row['delta_ci95'][1]:.4f}]."
        )
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report["primary"], indent=2))


if __name__ == "__main__":
    main()
