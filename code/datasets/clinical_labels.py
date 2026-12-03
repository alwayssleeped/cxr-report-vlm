import math

import pandas as pd
import torch


CHEXBERT_LABELS = (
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
)

CLINICAL_ALIASES = {
    "Enlarged Cardiomediastinum": ("cardiomediastinal enlargement", "enlarged cardiomediastinum"),
    "Cardiomegaly": ("cardiomegaly", "enlarged heart", "heart is enlarged"),
    "Lung Opacity": ("lung opacity", "pulmonary opacity", "airspace opacity"),
    "Lung Lesion": ("lung lesion", "pulmonary nodule", "lung mass"),
    "Edema": ("pulmonary edema", "interstitial edema", "vascular congestion"),
    "Consolidation": ("consolidation", "airspace disease"),
    "Pneumonia": ("pneumonia", "infection"),
    "Atelectasis": ("atelectasis", "subsegmental collapse"),
    "Pneumothorax": ("pneumothorax",),
    "Pleural Effusion": ("pleural effusion", "pleural fluid"),
    "Pleural Other": ("pleural thickening", "pleural abnormality"),
    "Fracture": ("fracture", "rib fracture"),
    "Support Devices": ("support device", "central line", "endotracheal tube", "pacemaker"),
}


def encode_clinical_labels(
    row,
    uncertain_target=0.5,
    uncertain_weight=0.5,
    missing_weight=0.0,
):
    targets = []
    weights = []
    for label in CHEXBERT_LABELS:
        value = pd.to_numeric(row.get(label, float("nan")), errors="coerce")
        if pd.isna(value):
            targets.append(0.0)
            weights.append(float(missing_weight))
        elif value == 1:
            targets.append(1.0)
            weights.append(1.0)
        elif value == -1:
            targets.append(float(uncertain_target))
            weights.append(float(uncertain_weight))
        else:
            targets.append(0.0)
            weights.append(1.0)
    return torch.tensor(targets), torch.tensor(weights)


def certain_positive_rates(frame, sample_probabilities=None, fallback=0.5):
    if sample_probabilities is None:
        probabilities = torch.full(
            (len(frame),),
            1.0 / max(len(frame), 1),
            dtype=torch.float64,
        )
    else:
        probabilities = torch.as_tensor(sample_probabilities, dtype=torch.float64)
        if probabilities.numel() != len(frame):
            raise ValueError("sample_probabilities must match the frame length")
        probability_sum = probabilities.sum()
        if probability_sum <= 0:
            raise ValueError("sample_probabilities must have positive total mass")
        probabilities = probabilities / probability_sum

    rates = {}
    for label in CHEXBERT_LABELS:
        values = torch.tensor(
            pd.to_numeric(frame[label], errors="coerce").to_numpy(),
            dtype=torch.float64,
        )
        certain = values.eq(0) | values.eq(1)
        valid_mass = probabilities[certain].sum()
        if valid_mass > 0:
            positive_mass = probabilities[values.eq(1)].sum()
            rates[label] = float(positive_mass / valid_mass)
        else:
            rates[label] = float(fallback)
    return rates


def positive_weights_from_rates(rates, maximum=5.0):
    weights = []
    for label in CHEXBERT_LABELS:
        rate = min(max(float(rates[label]), 1e-4), 1.0 - 1e-4)
        weights.append(min(math.sqrt((1.0 - rate) / rate), maximum))
    return torch.tensor(weights, dtype=torch.float32)


def clinical_token_weights(
    tokenizer,
    input_ids,
    row,
    positive_weight=3.0,
    uncertain_weight=2.0,
):
    weights = torch.ones_like(input_ids, dtype=torch.float32)
    token_ids = input_ids.tolist()
    for label, aliases in CLINICAL_ALIASES.items():
        value = pd.to_numeric(row.get(label, 0), errors="coerce")
        if pd.isna(value) or value not in (1, -1):
            continue
        weight = positive_weight if value == 1 else uncertain_weight
        for alias in aliases:
            variants = {
                tuple(tokenizer(alias, add_special_tokens=False)["input_ids"]),
                tuple(tokenizer(f" {alias}", add_special_tokens=False)["input_ids"]),
            }
            for alias_ids in variants:
                if not alias_ids:
                    continue
                width = len(alias_ids)
                for start in range(0, len(token_ids) - width + 1):
                    if tuple(token_ids[start : start + width]) == alias_ids:
                        weights[start : start + width] = torch.maximum(
                            weights[start : start + width],
                            torch.full((width,), weight, dtype=torch.float32),
                        )
    return weights
