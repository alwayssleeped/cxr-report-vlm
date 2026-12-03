import argparse
import json
import os
import re
from collections import Counter

import numpy as np
from tqdm import tqdm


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


def load_predictions(path):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        data = data.get("results", data)
    return data


def clean(text):
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"[^a-z0-9\s\.]", "", text)


class EmptyWordNet:
    def synsets(self, _word):
        return []


def text_metrics(args, data):
    import torch
    from bert_score import score as bert_score
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
    from nltk.translate.meteor_score import meteor_score
    from rouge_score import rouge_scorer

    references = [clean(item["reference"]) for item in data]
    predictions = [clean(item["prediction"]) for item in data]
    ref_tokens = [text.split() for text in references]
    pred_tokens = [text.split() for text in predictions]
    list_of_refs = [[tokens] for tokens in ref_tokens]
    smoothing = SmoothingFunction().method1
    bleu_weights = {
        "bleu_1": (1.0, 0.0, 0.0, 0.0),
        "bleu_2": (0.5, 0.5, 0.0, 0.0),
        "bleu_3": (1 / 3, 1 / 3, 1 / 3, 0.0),
        "bleu_4": (0.25, 0.25, 0.25, 0.25),
    }
    metrics = {
        name: corpus_bleu(list_of_refs, pred_tokens, weights=weights, smoothing_function=smoothing)
        for name, weights in bleu_weights.items()
    }

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge = {name: [] for name in ["rouge1", "rouge2", "rougeL"]}
    meteor = []
    empty_wordnet = EmptyWordNet()
    for reference, prediction, ref_tok, pred_tok in tqdm(
        zip(references, predictions, ref_tokens, pred_tokens),
        total=len(data),
        desc="ROUGE/METEOR",
    ):
        scores = scorer.score(reference, prediction)
        for name in rouge:
            rouge[name].append(scores[name].fmeasure)
        meteor.append(meteor_score([ref_tok], pred_tok, wordnet=empty_wordnet))
    metrics.update({name: float(np.mean(values)) for name, values in rouge.items()})
    metrics["meteor"] = float(np.mean(meteor))

    if args.skip_bertscore:
        metrics.update({
            "bertscore_precision": None,
            "bertscore_recall": None,
            "bertscore_f1": None,
            "bertscore_skipped_reason": "disabled_by_cli",
        })
    else:
        precision, recall, f1 = bert_score(
            predictions,
            references,
            model_type=args.bert_model,
            device=args.device,
            batch_size=args.bert_batch_size,
            verbose=True,
            rescale_with_baseline=False,
        )
        metrics.update({
            "bertscore_precision": float(precision.mean()),
            "bertscore_recall": float(recall.mean()),
            "bertscore_f1": float(f1.mean()),
        })
    metrics.update({
        "avg_reference_words": float(np.mean([len(tokens) for tokens in ref_tokens])),
        "avg_prediction_words": float(np.mean([len(tokens) for tokens in pred_tokens])),
        "empty_predictions": int(sum(not tokens for tokens in pred_tokens)),
    })

    normalized_counts = Counter(predictions)
    metrics["unique_predictions"] = len(normalized_counts)
    metrics["unique_prediction_ratio"] = len(normalized_counts) / len(predictions)
    metrics["no_acute_phrase_ratio"] = sum(
        "no acute cardiopulmonary" in prediction for prediction in predictions
    ) / len(predictions)
    metrics["top_repeated_predictions"] = [
        {"count": count, "prediction": prediction}
        for prediction, count in normalized_counts.most_common(20)
    ]
    with open(args.text_output, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


def chexbert_metrics(args, data):
    import f1chexbert.f1chexbert as chexbert_module
    from f1chexbert import F1CheXbert

    def compatible_tokenize(impressions, tokenizer):
        normalized = impressions.astype(str).str.strip()
        normalized = normalized.str.replace("\n", " ", regex=False)
        normalized = normalized.str.replace(r"\s+", " ", regex=True).str.strip()
        encoded = []
        for text in normalized:
            if text:
                token_ids = tokenizer.convert_tokens_to_ids(tokenizer.tokenize(text))
                token_ids = [tokenizer.cls_token_id, *token_ids, tokenizer.sep_token_id]
                if len(token_ids) > 512:
                    token_ids = token_ids[:511] + [tokenizer.sep_token_id]
                encoded.append(token_ids)
            else:
                encoded.append([tokenizer.cls_token_id, tokenizer.sep_token_id])
        return encoded

    chexbert_module.tokenize = compatible_tokenize
    labeler = F1CheXbert(device=args.device)
    rows = []
    shard = data[args.shard_index :: args.world_size]
    for item in tqdm(shard, desc=f"CheXbert shard {args.shard_index}"):
        rows.append({
            "dataset_index": item["dataset_index"],
            "prediction_labels": labeler.get_label(item["prediction"], mode="rrg"),
            "reference_labels": labeler.get_label(item["reference"], mode="rrg"),
        })
    with open(args.chexbert_output, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False)
    print(f"Saved {len(rows)} CheXbert rows to {args.chexbert_output}")


def load_completed_radgraph(path):
    rows = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    rows[row["dataset_index"]] = row
    return rows


def radgraph_metrics(args, data):
    from radgraph import F1RadGraph

    scorer = F1RadGraph(
        reward_level="all",
        model_type="radgraph",
        cuda=int(args.device.split(":")[-1]),
        model_cache_dir=args.radgraph_cache,
    )
    completed = load_completed_radgraph(args.radgraph_output)
    shard = [
        item for item in data[args.shard_index :: args.world_size]
        if item["dataset_index"] not in completed
    ]
    with open(args.radgraph_output, "a", encoding="utf-8", buffering=1) as handle:
        for start in tqdm(range(0, len(shard), args.radgraph_chunk), desc=f"RadGraph shard {args.shard_index}"):
            chunk = shard[start : start + args.radgraph_chunk]
            references = [item["reference"] for item in chunk]
            predictions = [item["prediction"] for item in chunk]
            _, rewards, _, _ = scorer(refs=references, hyps=predictions)
            for item, simple, partial, complete in zip(chunk, rewards[0], rewards[1], rewards[2]):
                handle.write(json.dumps({
                    "dataset_index": item["dataset_index"],
                    "simple": float(simple),
                    "partial": float(partial),
                    "complete": float(complete),
                }) + "\n")


def summarize(args, data):
    from sklearn.metrics import precision_recall_fscore_support

    with open(args.text_output, encoding="utf-8") as handle:
        final = {"text_metrics": json.load(handle)}

    chexbert_rows = []
    for rank in range(args.world_size):
        path = args.chexbert_pattern.format(rank=rank)
        with open(path, encoding="utf-8") as handle:
            chexbert_rows.extend(json.load(handle))
    chexbert_rows.sort(key=lambda row: row["dataset_index"])
    predicted = np.asarray([row["prediction_labels"] for row in chexbert_rows])
    reference = np.asarray([row["reference_labels"] for row in chexbert_rows])
    precision, recall, f1, support = precision_recall_fscore_support(
        reference, predicted, average=None, zero_division=0
    )
    micro = precision_recall_fscore_support(reference, predicted, average="micro", zero_division=0)
    macro = precision_recall_fscore_support(reference, predicted, average="macro", zero_division=0)
    final["chexbert"] = {
        "samples": len(chexbert_rows),
        "micro_precision": float(micro[0]),
        "micro_recall": float(micro[1]),
        "micro_f1": float(micro[2]),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "per_label": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "reference_positive": int(support[index]),
                "omissions": int(((reference[:, index] == 1) & (predicted[:, index] == 0)).sum()),
                "hallucinations": int(((reference[:, index] == 0) & (predicted[:, index] == 1)).sum()),
            }
            for index, label in enumerate(LABELS)
        },
    }

    radgraph_rows = []
    for rank in range(args.world_size):
        path = args.radgraph_pattern.format(rank=rank)
        with open(path, encoding="utf-8") as handle:
            radgraph_rows.extend(json.loads(line) for line in handle if line.strip())
    radgraph_rows.sort(key=lambda row: row["dataset_index"])
    final["radgraph"] = {
        "samples": len(radgraph_rows),
        "simple_f1": float(np.mean([row["simple"] for row in radgraph_rows])),
        "partial_f1": float(np.mean([row["partial"] for row in radgraph_rows])),
        "complete_f1": float(np.mean([row["complete"] for row in radgraph_rows])),
    }

    indexed_data = {item["dataset_index"]: item for item in data}
    error_rows = []
    for row in chexbert_rows:
        index = row["dataset_index"]
        pred_labels = np.asarray(row["prediction_labels"])
        ref_labels = np.asarray(row["reference_labels"])
        omissions = [LABELS[i] for i in np.where((ref_labels == 1) & (pred_labels == 0))[0]]
        hallucinations = [LABELS[i] for i in np.where((ref_labels == 0) & (pred_labels == 1))[0]]
        if omissions or hallucinations:
            item = indexed_data[index]
            error_rows.append({
                "dataset_index": index,
                "image_id": item["image_id"],
                "image_path": item["image_path"],
                "omissions": omissions,
                "hallucinations": hallucinations,
                "prediction": item["prediction"],
                "reference": item["reference"],
                "error_count": len(omissions) + len(hallucinations),
            })
    error_rows.sort(key=lambda row: (-row["error_count"], row["dataset_index"]))
    with open(args.error_output, "w", encoding="utf-8") as handle:
        json.dump(error_rows[:500], handle, indent=2, ensure_ascii=False)
    with open(args.final_output, "w", encoding="utf-8") as handle:
        json.dump(final, handle, indent=2, ensure_ascii=False)
    print(json.dumps(final, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["text", "chexbert", "radgraph", "summarize"], required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--bert-model", default="roberta-large")
    parser.add_argument("--bert-batch-size", type=int, default=32)
    parser.add_argument("--skip-bertscore", action="store_true")
    parser.add_argument("--radgraph-chunk", type=int, default=50)
    parser.add_argument("--radgraph-cache", default="outputs/radgraph_cache")
    parser.add_argument("--text-output", default="outputs/test_text_metrics.json")
    parser.add_argument("--chexbert-output", default="outputs/chexbert_part.json")
    parser.add_argument("--chexbert-pattern", default="outputs/chexbert_part{rank}.json")
    parser.add_argument("--radgraph-output", default="outputs/radgraph_part.jsonl")
    parser.add_argument("--radgraph-pattern", default="outputs/radgraph_part{rank}.jsonl")
    parser.add_argument("--error-output", default="outputs/clinical_error_samples.json")
    parser.add_argument("--final-output", default="outputs/test_metrics_complete.json")
    args = parser.parse_args()
    data = load_predictions(args.predictions)
    if args.phase == "text":
        text_metrics(args, data)
    elif args.phase == "chexbert":
        chexbert_metrics(args, data)
    elif args.phase == "radgraph":
        radgraph_metrics(args, data)
    else:
        summarize(args, data)


if __name__ == "__main__":
    main()
