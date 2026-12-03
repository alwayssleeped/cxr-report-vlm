"""
ArkQwenForCausalLM: frozen Ark+ + trainable Region Adapter/Perceiver + frozen Qwen.

This implements the architecture described in ARCHITECTURE_NOTES.md:
    image -> Ark+ 48x48 Stage-3 features -> Region Adapter
          -> Perceiver Resampler -> projector -> Qwen hidden space
          -> concatenate with text embeddings -> frozen Qwen loss/generation.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from itertools import chain
from transformers import AutoModelForCausalLM, AutoTokenizer

from .ark_wrapper import ArkWrapper
from datasets.clinical_labels import CHEXBERT_LABELS


class RegionAdapter(nn.Module):
    """Per-token residual MLP for refining Ark region features."""

    def __init__(self, dim=768, adapter_dim=None):
        super().__init__()
        adapter_dim = adapter_dim or dim * 4
        self.norm = nn.LayerNorm(dim)
        self.adapter = nn.Sequential(
            nn.Linear(dim, adapter_dim),
            nn.GELU(),
            nn.Linear(adapter_dim, dim),
        )

    def forward(self, x):
        return x + self.adapter(self.norm(x))


class SpatialPositionEncoding(nn.Module):
    """Adds explicit normalized 2D coordinates before Perceiver resampling."""

    def __init__(self, dim=768):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(6, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, tokens):
        _, token_count, _ = tokens.shape
        grid_size = int(math.sqrt(token_count))
        if grid_size * grid_size != token_count:
            raise ValueError(f"Spatial tokens must form a square grid, got {token_count}")
        axis = torch.linspace(-1.0, 1.0, grid_size, device=tokens.device, dtype=tokens.dtype)
        y_coord, x_coord = torch.meshgrid(axis, axis, indexing="ij")
        coordinates = torch.stack(
            (
                x_coord,
                y_coord,
                x_coord * y_coord,
                x_coord.square(),
                y_coord.square(),
                torch.sqrt(x_coord.square() + y_coord.square() + 1e-6),
            ),
            dim=-1,
        ).reshape(1, token_count, 6)
        position = self.projection(coordinates)
        return tokens + torch.tanh(self.scale).to(tokens.dtype) * position


class PerceiverLayer(nn.Module):
    """One cross-attention resampling block."""

    def __init__(self, dim=768, num_heads=8):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, queries, visual_tokens, return_attention=False):
        attn_out, attention = self.cross_attn(
            queries,
            visual_tokens,
            visual_tokens,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        queries = self.norm1(queries + attn_out)
        queries = self.norm2(queries + self.ffn(queries))
        return queries, attention


class PerceiverResampler(nn.Module):
    """Compresses dense visual tokens into a fixed number of learnable queries."""

    def __init__(self, dim=768, num_queries=64, num_layers=2, num_heads=8):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, num_queries, dim) * 0.02)
        self.layers = nn.ModuleList(
            [PerceiverLayer(dim=dim, num_heads=num_heads) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, return_attentions=False):
        batch_size = x.shape[0]
        queries = self.query.expand(batch_size, -1, -1)
        attentions = []
        for layer in self.layers:
            queries, attention = layer(
                queries,
                x,
                return_attention=return_attentions,
            )
            if return_attentions:
                attentions.append(attention)
        queries = self.norm(queries)
        if return_attentions:
            return queries, attentions
        return queries


class ArkQwenForCausalLM(nn.Module):
    def __init__(
        self,
        ark_ckpt_path,
        qwen_path,
        num_visual_tokens=64,
        adapter_input_dim=768,
        adapter_hidden_dim=3072,
        qwen_hidden_dim=3584,
        ark_return_stage=3,
        perceiver_layers=2,
        perceiver_heads=8,
    ):
        super().__init__()

        self.num_visual_tokens = num_visual_tokens
        self.qwen_hidden_dim = qwen_hidden_dim
        self.ark_return_stage = ark_return_stage
        self.qwen_path = qwen_path
        self._target_device = None

        self.ark_wrapper = ArkWrapper(ark_ckpt_path, freeze=True)
        self.region_adapter = RegionAdapter(
            dim=adapter_input_dim,
            adapter_dim=adapter_hidden_dim,
        )
        self.spatial_position = SpatialPositionEncoding(dim=adapter_input_dim)
        self.perceiver = PerceiverResampler(
            dim=adapter_input_dim,
            num_queries=num_visual_tokens,
            num_layers=perceiver_layers,
            num_heads=perceiver_heads,
        )
        self.vision_projector = nn.Linear(adapter_input_dim, qwen_hidden_dim)
        self.clinical_head = nn.Sequential(
            nn.LayerNorm(adapter_input_dim),
            nn.Linear(adapter_input_dim, len(CHEXBERT_LABELS)),
        )

        self._qwen = None
        self.default_ablation = None

    @property
    def qwen(self):
        if self._qwen is None:
            self._load_qwen()
        return self._qwen

    def _load_qwen(self):
        print(f"[ArkQwen] Loading Qwen2.5-7B-Instruct from {self.qwen_path} ...")
        self._qwen = AutoModelForCausalLM.from_pretrained(
            self.qwen_path,
            torch_dtype=torch.bfloat16,
            device_map=(
                {"": str(self._target_device)}
                if self._target_device is not None
                else "auto"
            ),
            trust_remote_code=True,
        )
        self._qwen.config.use_cache = False
        for param in self._qwen.parameters():
            param.requires_grad = False
        self._qwen.eval()
        print("[ArkQwen] Qwen loaded and frozen.")

    def to(self, device):
        self._target_device = torch.device(device)
        self.ark_wrapper.to(device)
        self.region_adapter.to(device)
        self.spatial_position.to(device)
        self.perceiver.to(device)
        self.vision_projector.to(device)
        self.clinical_head.to(device)
        if self._qwen is not None:
            self._qwen.to(device)
        return self

    def train(self, mode=True):
        super().train(mode)
        self.ark_wrapper.eval()
        if self._qwen is not None:
            self._qwen.eval()
        return self

    def trainable_modules(self):
        return nn.ModuleList([
            self.region_adapter,
            self.spatial_position,
            self.perceiver,
            self.vision_projector,
            self.clinical_head,
        ])

    def trainable_parameters(self):
        parameters = chain(
            self.region_adapter.parameters(),
            self.spatial_position.parameters(),
            self.perceiver.parameters(),
            self.vision_projector.parameters(),
            self.clinical_head.parameters(),
        )
        return (parameter for parameter in parameters if parameter.requires_grad)

    def configure_ablation(self, ablation=None):
        valid = {None, "region_adapter", "spatial_position", "perceiver", "vision_projector"}
        if ablation not in valid:
            raise ValueError(f"Unknown ablation: {ablation}")
        self.default_ablation = ablation
        frozen_module = {
            "region_adapter": self.region_adapter,
            "spatial_position": self.spatial_position,
            "perceiver": self.perceiver,
            "vision_projector": self.vision_projector,
        }.get(ablation)
        if frozen_module is not None:
            for parameter in frozen_module.parameters():
                parameter.requires_grad = False

    def parameter_report(self):
        def count(module):
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            total = sum(p.numel() for p in module.parameters())
            return trainable, total

        report = {
            "ark_wrapper": count(self.ark_wrapper),
            "region_adapter": count(self.region_adapter),
            "spatial_position": count(self.spatial_position),
            "perceiver": count(self.perceiver),
            "vision_projector": count(self.vision_projector),
            "clinical_head": count(self.clinical_head),
        }
        if self._qwen is not None:
            report["qwen"] = count(self._qwen)
        return report

    def trainable_state_dict(self):
        return {
            "region_adapter": self.region_adapter.state_dict(),
            "spatial_position": self.spatial_position.state_dict(),
            "perceiver": self.perceiver.state_dict(),
            "vision_projector": self.vision_projector.state_dict(),
            "clinical_head": self.clinical_head.state_dict(),
        }

    def load_trainable_state_dict(self, state_dict):
        if "region_adapter" in state_dict:
            self.region_adapter.load_state_dict(state_dict["region_adapter"])
            self.perceiver.load_state_dict(state_dict["perceiver"])
            self.vision_projector.load_state_dict(state_dict["vision_projector"])
            if "spatial_position" in state_dict:
                self.spatial_position.load_state_dict(state_dict["spatial_position"])
            if "clinical_head" in state_dict:
                self.clinical_head.load_state_dict(state_dict["clinical_head"])
        elif "adapter_state_dict" in state_dict:
            raise KeyError(
                "This checkpoint contains the old VisualAdapter weights. "
                "Start a new run for the RegionAdapter+Perceiver architecture."
            )
        else:
            raise KeyError("Checkpoint does not contain trainable module weights.")

    def _pool_without_perceiver(self, visual_tokens):
        batch_size, token_count, channels = visual_tokens.shape
        source_size = int(math.sqrt(token_count))
        target_size = int(math.sqrt(self.num_visual_tokens))
        if source_size * source_size != token_count:
            raise ValueError(f"Cannot spatially pool {token_count} visual tokens")
        if target_size * target_size != self.num_visual_tokens:
            raise ValueError("num_visual_tokens must be square for Perceiver ablation")
        feature_map = visual_tokens.transpose(1, 2).reshape(
            batch_size, channels, source_size, source_size
        )
        return F.adaptive_avg_pool2d(
            feature_map, (target_size, target_size)
        ).flatten(2).transpose(1, 2)

    def encode_visual(self, pixel_values, ablation=None, return_intermediates=False):
        ablation = self.default_ablation if ablation is None else ablation
        with torch.no_grad():
            stage_feat = self.ark_wrapper(pixel_values, return_stage=self.ark_return_stage)
        region_feat = (
            stage_feat
            if ablation == "region_adapter"
            else self.region_adapter(stage_feat)
        )
        positioned_feat = (
            region_feat
            if ablation == "spatial_position"
            else self.spatial_position(region_feat)
        )
        attentions = None
        if ablation == "perceiver":
            perceiver_tokens = self._pool_without_perceiver(positioned_feat)
        elif return_intermediates:
            perceiver_tokens, attentions = self.perceiver(
                positioned_feat,
                return_attentions=True,
            )
        else:
            perceiver_tokens = self.perceiver(positioned_feat)
        projected_tokens = self.vision_projector(perceiver_tokens)
        if ablation == "vision_projector":
            projected_tokens = F.linear(
                perceiver_tokens,
                self.vision_projector.weight.detach(),
                (
                    self.vision_projector.bias.detach()
                    if self.vision_projector.bias is not None
                    else None
                ),
            )
        clinical_logits = self.clinical_head(perceiver_tokens.mean(dim=1))
        if return_intermediates:
            return projected_tokens, clinical_logits, {
                "stage_tokens": stage_feat,
                "region_tokens": region_feat,
                "positioned_tokens": positioned_feat,
                "perceiver_tokens": perceiver_tokens,
                "projected_tokens": projected_tokens,
                "attentions": attentions,
            }
        return projected_tokens, clinical_logits

    def extract_visual_tokens(self, pixel_values, ablation=None):
        visual_tokens, _ = self.encode_visual(pixel_values, ablation=ablation)
        return visual_tokens

    def _embedding_device(self):
        return self.qwen.get_input_embeddings().weight.device

    def forward(
        self,
        pixel_values,
        input_ids,
        attention_mask=None,
        labels=None,
        clinical_labels=None,
        clinical_label_weights=None,
        clinical_pos_weight=None,
        clinical_loss_weight=0.0,
        token_loss_weights=None,
        grounding_masks=None,
        grounding_valid=None,
        grounding_loss_weight=0.0,
        grounding_topk_queries=4,
        ablation=None,
    ):
        batch_size, seq_len = input_ids.shape
        num_visual = self.num_visual_tokens

        visual_intermediates = None
        if grounding_masks is not None and grounding_loss_weight > 0:
            visual_tokens, clinical_logits, visual_intermediates = self.encode_visual(
                pixel_values,
                ablation=ablation,
                return_intermediates=True,
            )
        else:
            visual_tokens, clinical_logits = self.encode_visual(
                pixel_values,
                ablation=ablation,
            )

        text_device = self._embedding_device()
        input_ids = input_ids.to(text_device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(text_device)

        text_embeds = self.qwen.get_input_embeddings()(input_ids)
        visual_tokens = visual_tokens.to(device=text_embeds.device, dtype=text_embeds.dtype)
        inputs_embeds = torch.cat([visual_tokens, text_embeds], dim=1)

        vis_mask = torch.ones(
            batch_size,
            num_visual,
            dtype=attention_mask.dtype if attention_mask is not None else torch.long,
            device=inputs_embeds.device,
        )
        if attention_mask is None:
            attention_mask = torch.ones(
                batch_size, seq_len, dtype=torch.long, device=inputs_embeds.device
            )
        combined_mask = torch.cat([vis_mask, attention_mask.to(inputs_embeds.device)], dim=1)

        if labels is None:
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100
        else:
            labels = labels.to(text_device)

        vis_labels = torch.full(
            (batch_size, num_visual),
            -100,
            dtype=labels.dtype,
            device=inputs_embeds.device,
        )
        combined_labels = torch.cat([vis_labels, labels.to(inputs_embeds.device)], dim=1)

        outputs = self.qwen(
            inputs_embeds=inputs_embeds,
            attention_mask=combined_mask,
            labels=combined_labels,
            use_cache=False,
        )
        lm_loss = outputs.loss
        factual_lm_loss = lm_loss
        if token_loss_weights is not None:
            visual_weights = torch.zeros(
                (batch_size, num_visual),
                device=inputs_embeds.device,
                dtype=torch.float32,
            )
            combined_weights = torch.cat(
                (
                    visual_weights,
                    token_loss_weights.to(inputs_embeds.device, dtype=torch.float32),
                ),
                dim=1,
            )
            shifted_logits = outputs.logits[:, :-1].float()
            shifted_labels = combined_labels[:, 1:]
            shifted_weights = combined_weights[:, 1:]
            valid = shifted_labels.ne(-100)
            token_losses = F.cross_entropy(
                shifted_logits.reshape(-1, shifted_logits.shape[-1]),
                shifted_labels.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).reshape_as(shifted_labels)
            effective_weights = shifted_weights * valid
            factual_lm_loss = (
                token_losses * effective_weights
            ).sum() / effective_weights.sum().clamp_min(1.0)
            outputs.loss = factual_lm_loss
        clinical_loss = None
        if clinical_labels is not None and clinical_loss_weight > 0:
            targets = clinical_labels.to(clinical_logits.device, dtype=clinical_logits.dtype)
            element_loss = F.binary_cross_entropy_with_logits(
                clinical_logits,
                targets,
                pos_weight=(
                    clinical_pos_weight.to(clinical_logits.device, dtype=clinical_logits.dtype)
                    if clinical_pos_weight is not None
                    else None
                ),
                reduction="none",
            )
            if clinical_label_weights is not None:
                label_weights = clinical_label_weights.to(
                    clinical_logits.device,
                    dtype=clinical_logits.dtype,
                )
                element_loss = element_loss * label_weights
                clinical_loss = element_loss.sum() / label_weights.sum().clamp_min(1.0)
            else:
                clinical_loss = element_loss.mean()
            outputs.loss = factual_lm_loss + clinical_loss_weight * clinical_loss
        grounding_loss = None
        if visual_intermediates is not None:
            attentions = visual_intermediates["attentions"]
            if attentions:
                attention = attentions[-1].float().mean(dim=1).clamp_min(1e-8)
                masks = grounding_masks.to(attention.device, dtype=torch.float32)
                masks = masks / masks.sum(dim=-1, keepdim=True).clamp_min(1.0)
                target_log = masks.clamp_min(1e-8).log()
                query_kl = (
                    masks[:, None, :] * (target_log[:, None, :] - attention.log())
                ).sum(dim=-1)
                topk = min(max(int(grounding_topk_queries), 1), query_kl.shape[1])
                per_sample_loss = query_kl.topk(topk, dim=1, largest=False).values.mean(dim=1)
                if grounding_valid is None:
                    valid = grounding_masks.sum(dim=-1).gt(0)
                else:
                    valid = grounding_valid.to(attention.device).bool()
                if valid.any():
                    grounding_loss = per_sample_loss[valid].mean()
                    outputs.loss = outputs.loss + grounding_loss_weight * grounding_loss
        outputs.lm_loss = lm_loss
        outputs.factual_lm_loss = factual_lm_loss
        outputs.clinical_loss = clinical_loss
        outputs.clinical_logits = clinical_logits
        outputs.grounding_loss = grounding_loss
        return outputs

    def generate(
        self,
        pixel_values,
        instruction,
        tokenizer=None,
        max_new_tokens=512,
        clinical_guidance=False,
        clinical_guidance_threshold=0.5,
        ablation=None,
        **gen_kwargs,
    ):
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(self.qwen_path, trust_remote_code=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

        if isinstance(instruction, str):
            instruction = [instruction]

        visual_tokens, clinical_logits = self.encode_visual(
            pixel_values,
            ablation=ablation,
        )
        if clinical_guidance:
            probabilities = torch.sigmoid(clinical_logits).detach().cpu()
            guided_instructions = []
            for text, row in zip(instruction, probabilities):
                candidates = [
                    (CHEXBERT_LABELS[index], float(row[index]))
                    for index in range(len(CHEXBERT_LABELS) - 1)
                    if float(row[index]) >= clinical_guidance_threshold
                ]
                candidates.sort(key=lambda item: item[1], reverse=True)
                if candidates and float(row[-1]) < clinical_guidance_threshold:
                    findings = ", ".join(label for label, _ in candidates[:4])
                    text = (
                        f"{text}\nExplicitly assess the visually supported abnormalities, "
                        f"especially: {findings}. Do not default to a normal template."
                    )
                guided_instructions.append(text)
            instruction = guided_instructions

        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for text in instruction
        ]
        original_padding_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        try:
            text_inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            )
        finally:
            tokenizer.padding_side = original_padding_side

        text_device = self._embedding_device()
        input_ids = text_inputs["input_ids"].to(text_device)
        attn_mask = text_inputs["attention_mask"].to(text_device)

        text_embeds = self.qwen.get_input_embeddings()(input_ids)
        visual_tokens = visual_tokens.to(device=text_embeds.device, dtype=text_embeds.dtype)

        batch_size, num_visual, _ = visual_tokens.shape
        inputs_embeds = torch.cat([visual_tokens, text_embeds], dim=1)
        vis_mask = torch.ones(
            batch_size,
            num_visual,
            dtype=attn_mask.dtype,
            device=inputs_embeds.device,
        )
        combined_mask = torch.cat([vis_mask, attn_mask.to(inputs_embeds.device)], dim=1)

        output_ids = self.qwen.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=combined_mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            **gen_kwargs,
        )

        return tokenizer.batch_decode(output_ids, skip_special_tokens=True)

    @torch.no_grad()
    def debug_checks(self, pixel_values, input_ids, attention_mask=None, labels=None, output_dir=None):
        import json as _json
        import os as _os

        print("\n" + "=" * 60)
        print("DEBUG CHECKS - ArkQwenForCausalLM")
        print("=" * 60)

        shapes = self.ark_wrapper.get_all_stage_shapes(pixel_values)
        if output_dir is not None:
            _os.makedirs(output_dir, exist_ok=True)
            with open(_os.path.join(output_dir, "stage_shapes.json"), "w") as f:
                _json.dump(shapes, f, indent=2)

        with torch.no_grad():
            stage_feat = self.ark_wrapper(pixel_values, return_stage=self.ark_return_stage)
        visual_tokens, clinical_logits, intermediates = self.encode_visual(
            pixel_values,
            return_intermediates=True,
        )
        region_feat = intermediates["region_tokens"]
        perceiver_tokens = intermediates["perceiver_tokens"]

        print(f"Ark selected feature: {list(stage_feat.shape)}")
        print(f"RegionAdapter out:    {list(region_feat.shape)}")
        print(f"Perceiver out:        {list(perceiver_tokens.shape)}")
        print(f"Visual tokens: {list(visual_tokens.shape)}")
        print(f"Clinical logits: {list(clinical_logits.shape)}")
        print(f"Input ids:     {list(input_ids.shape)}")
        if labels is not None:
            supervised = int((labels != -100).sum().item())
            print(f"Supervised text tokens: {supervised}")

        report = self.parameter_report()
        for name, (trainable, total) in report.items():
            print(f"{name:16s} trainable: {trainable:,} / total: {total:,}")
        trainable = sum(v[0] for v in report.values())
        print(f"Total trainable parameters: {trainable:,}")
        print("=" * 60 + "\n")
