"""
MIMIC-CXR dataset for Ark + Qwen report-generation alignment.
"""
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from PIL import Image
from torchvision import transforms

from .clinical_labels import clinical_token_weights, encode_clinical_labels


def build_chat_text(tokenizer, instruction, answer=None):
    messages = [{"role": "user", "content": str(instruction)}]
    if answer is None:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": str(answer)}],
        tokenize=False,
        add_generation_prompt=False,
    )
    return prompt_text, full_text


class MimicCXRDataset(Dataset):
    def __init__(
        self,
        csv_path,
        tokenizer,
        image_size=768,
        max_length=512,
        is_train=True,
        max_samples=None,
        clinical_token_weight=3.0,
        uncertain_token_weight=2.0,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_train = is_train
        self.clinical_token_weight = clinical_token_weight
        self.uncertain_token_weight = uncertain_token_weight

        df = pd.read_csv(csv_path)
        if max_samples is not None and max_samples < len(df):
            df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
        self.df = df

        self.image_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = row["image_path"]
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Failed to load image {image_path}: {exc}") from exc
        image = self.image_transform(image)

        instruction = row["instruction"]
        answer = row["answer"]
        clinical_labels, clinical_label_weights = encode_clinical_labels(row)

        if self.is_train:
            prompt_text, full_text = build_chat_text(self.tokenizer, instruction, answer)
            prompt_ids = self.tokenizer(
                prompt_text,
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_length,
            )["input_ids"]
            tokenized = self.tokenizer(
                full_text,
                add_special_tokens=False,
                max_length=self.max_length,
                truncation=True,
                return_tensors="pt",
            )

            input_ids = tokenized["input_ids"].squeeze(0)
            attention_mask = tokenized["attention_mask"].squeeze(0)
            labels = input_ids.clone()
            prompt_len = min(len(prompt_ids), self.max_length)
            labels[:prompt_len] = -100
            labels[attention_mask == 0] = -100
            token_loss_weights = clinical_token_weights(
                self.tokenizer,
                input_ids,
                row,
                positive_weight=self.clinical_token_weight,
                uncertain_weight=self.uncertain_token_weight,
            )
            token_loss_weights[labels == -100] = 0.0

            return {
                "image": image,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "pad_token_id": self.tokenizer.pad_token_id,
                "clinical_labels": clinical_labels,
                "clinical_label_weights": clinical_label_weights,
                "token_loss_weights": token_loss_weights,
            }

        return {
            "image": image,
            "instruction": instruction,
            "answer": answer,
            "image_id": str(row.get("study_id", idx)),
            "image_path": image_path,
            "clinical_labels": clinical_labels,
            "clinical_label_weights": clinical_label_weights,
        }


def collate_fn_train(batch):
    images = torch.stack([item["image"] for item in batch])
    pad_token_id = batch[0]["pad_token_id"]
    input_ids = pad_sequence(
        [item["input_ids"] for item in batch],
        batch_first=True,
        padding_value=pad_token_id,
    )
    attention_mask = pad_sequence(
        [item["attention_mask"] for item in batch],
        batch_first=True,
        padding_value=0,
    )
    labels = pad_sequence(
        [item["labels"] for item in batch],
        batch_first=True,
        padding_value=-100,
    )
    token_loss_weights = pad_sequence(
        [item["token_loss_weights"] for item in batch],
        batch_first=True,
        padding_value=0.0,
    )
    return {
        "image": images,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "clinical_labels": torch.stack([item["clinical_labels"] for item in batch]),
        "clinical_label_weights": torch.stack(
            [item["clinical_label_weights"] for item in batch]
        ),
        "token_loss_weights": token_loss_weights,
    }


def collate_fn_eval(batch):
    images = torch.stack([item["image"] for item in batch])
    return {
        "image": images,
        "instruction": [item["instruction"] for item in batch],
        "answer": [item["answer"] for item in batch],
        "image_id": [item["image_id"] for item in batch],
        "image_path": [item["image_path"] for item in batch],
        "clinical_labels": torch.stack([item["clinical_labels"] for item in batch]),
        "clinical_label_weights": torch.stack(
            [item["clinical_label_weights"] for item in batch]
        ),
    }
