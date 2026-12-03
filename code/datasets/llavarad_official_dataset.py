"""Official LLaVA-Rad MIMIC-CXR annotations for the Ark-Qwen baseline."""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from torchvision import transforms


DEFAULT_INSTRUCTION = "Describe the findings of the chest x-ray."


class OfficialLlavaRadDataset(Dataset):
    def __init__(
        self,
        parquet_path,
        tokenizer,
        stage,
        image_size=768,
        max_text_length=1024,
        max_samples=None,
        sample_seed=42,
    ):
        if stage not in {"plain", "chat"}:
            raise ValueError(f"Unsupported stage: {stage}")
        self.parquet_path = Path(parquet_path)
        self.tokenizer = tokenizer
        self.stage = stage
        self.max_text_length = int(max_text_length)
        frame = pd.read_parquet(self.parquet_path)
        if max_samples is not None and max_samples < len(frame):
            frame = frame.sample(n=max_samples, random_state=sample_seed)
        self.frame = frame.reset_index(drop=True)
        self.image_transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    def __len__(self):
        return len(self.frame)

    def _append_or_preserve_eos(self, input_ids):
        eos_token_id = self.tokenizer.eos_token_id
        if eos_token_id is None:
            raise ValueError("Tokenizer must define eos_token_id")
        if not input_ids or input_ids[-1] != eos_token_id:
            input_ids = list(input_ids) + [eos_token_id]
        if len(input_ids) > self.max_text_length:
            input_ids = list(input_ids[: self.max_text_length])
            input_ids[-1] = eos_token_id
        return input_ids

    def _plain_tokens(self, answer):
        input_ids = self.tokenizer(
            answer,
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]
        input_ids = self._append_or_preserve_eos(input_ids)
        labels = list(input_ids)
        return input_ids, labels, 0

    def _chat_tokens(self, instruction, answer):
        messages = [{"role": "user", "content": instruction}]
        prompt_tokens = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        full_tokens = self.tokenizer.apply_chat_template(
            messages + [{"role": "assistant", "content": answer}],
            tokenize=True,
            add_generation_prompt=False,
        )
        prompt_ids = (
            prompt_tokens["input_ids"]
            if hasattr(prompt_tokens, "keys")
            else prompt_tokens
        )
        full_ids = (
            full_tokens["input_ids"]
            if hasattr(full_tokens, "keys")
            else full_tokens
        )
        full_ids = self._append_or_preserve_eos(full_ids)
        prompt_length = min(len(prompt_ids), len(full_ids))
        labels = list(full_ids)
        labels[:prompt_length] = [-100] * prompt_length
        return full_ids, labels, prompt_length

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        image_path = str(row["image_path"])
        try:
            with Image.open(image_path) as handle:
                image = self.image_transform(handle.convert("RGB"))
        except Exception as exc:
            raise RuntimeError(f"Failed to load image {image_path}: {exc}") from exc

        answer = str(row["answer"]).strip()
        if not answer:
            raise ValueError(f"Empty answer at dataset index {index}")
        instruction = str(row.get("instruction") or DEFAULT_INSTRUCTION).strip()
        instruction = instruction or DEFAULT_INSTRUCTION
        if self.stage == "plain":
            input_ids, labels, prompt_length = self._plain_tokens(answer)
        else:
            input_ids, labels, prompt_length = self._chat_tokens(instruction, answer)
        attention_mask = [1] * len(input_ids)
        supervised_tokens = sum(value != -100 for value in labels)
        if supervised_tokens == 0:
            raise ValueError(
                f"No supervised answer tokens for sample {row['sample_id']} "
                f"at max_text_length={self.max_text_length}"
            )

        return {
            "image": image,
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "pad_token_id": self.tokenizer.pad_token_id,
            "sample_id": str(row["sample_id"]),
            "subject_id": str(row["subject_id"]),
            "study_id": str(row["study_id"]),
            "image_id": str(row["image_id"]),
            "image_path": image_path,
            "generate_method": str(row["generate_method"]),
            "prompt_length": prompt_length,
            "supervised_tokens": supervised_tokens,
        }


def collate_official_llavarad(batch):
    pad_token_id = batch[0]["pad_token_id"]
    return {
        "image": torch.stack([item["image"] for item in batch]),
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
        "sample_id": [item["sample_id"] for item in batch],
        "subject_id": [item["subject_id"] for item in batch],
        "study_id": [item["study_id"] for item in batch],
        "image_id": [item["image_id"] for item in batch],
        "image_path": [item["image_path"] for item in batch],
        "generate_method": [item["generate_method"] for item in batch],
        "prompt_length": torch.tensor(
            [item["prompt_length"] for item in batch], dtype=torch.long
        ),
        "supervised_tokens": torch.tensor(
            [item["supervised_tokens"] for item in batch], dtype=torch.long
        ),
    }
