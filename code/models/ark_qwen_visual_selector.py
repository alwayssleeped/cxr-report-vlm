"""Qwen visual-token selection with conserved total visual attention.

Both groups use this eager attention implementation.  The selector group learns
a bounded query-key bias for each visual token, then subtracts a per-query
log-sum-exp correction.  This changes the distribution inside the visual prefix
without directly changing its total softmax mass.
"""
import math
from itertools import chain
from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

from .ark_qwen_official_baseline import ArkQwenOfficialBaseline


VALID_SELECTOR_MODES = {"none", "selector"}


def _visual_selector_attention_forward(
    self,
    hidden_states,
    position_embeddings,
    attention_mask,
    past_key_values=None,
    **kwargs,
):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    pre_rope_query = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(
        pre_rope_query,
        key_states,
        cos,
        sin,
    )

    if past_key_values is not None:
        key_states, value_states = past_key_values.update(
            key_states,
            value_states,
            self.layer_idx,
        )

    key_states = repeat_kv(key_states, self.num_key_value_groups)
    value_states = repeat_kv(value_states, self.num_key_value_groups)
    attention_scores = torch.matmul(
        query_states,
        key_states.transpose(2, 3),
    ) * self.scaling

    if attention_mask is not None:
        attention_scores = attention_scores + attention_mask

    selector_applied = False
    visual_key_count = min(self._visual_selector_num_tokens, key_states.shape[-2])
    text_queries = None
    if self._visual_selector_mode == "selector" and visual_key_count > 0:
        query_length = query_states.shape[-2]
        key_length = key_states.shape[-2]
        cache_position = kwargs.get("cache_position")
        if cache_position is not None and cache_position.numel() == query_length:
            query_positions = cache_position.to(attention_scores.device)
        else:
            query_positions = torch.arange(
                key_length - query_length,
                key_length,
                device=attention_scores.device,
            )
        text_queries = query_positions.ge(self._visual_selector_num_tokens)
        if bool(text_queries.any()):
            selector_query = torch.einsum(
                "bhqd,hdr->bhqr",
                query_states.float(),
                self.visual_selector_query.float(),
            )
            selector_key = torch.einsum(
                "bhkd,hdr->bhkr",
                key_states[..., :visual_key_count, :].float(),
                self.visual_selector_key.float(),
            )
            selector_logits = torch.einsum(
                "bhqr,bhkr->bhqk",
                selector_query,
                selector_key,
            ) / math.sqrt(self._visual_selector_rank)
            selector_logits = (
                selector_logits
                * self.visual_selector_gain.float()[None, :, None, None]
            )
            delta = self._visual_selector_max_bias * torch.tanh(selector_logits)

            original_visual = attention_scores[..., :visual_key_count].float()
            proposed_visual = original_visual + delta
            correction = torch.logsumexp(proposed_visual, dim=-1, keepdim=True)
            correction = correction - torch.logsumexp(
                original_visual,
                dim=-1,
                keepdim=True,
            )
            redistributed_visual = proposed_visual - correction
            query_mask = text_queries[None, None, :, None]
            selected_visual = torch.where(
                query_mask,
                redistributed_visual,
                original_visual,
            ).to(attention_scores.dtype)
            attention_scores = torch.cat(
                [selected_visual, attention_scores[..., visual_key_count:]],
                dim=-1,
            )
            selector_applied = True

            with torch.no_grad():
                text_delta = delta[:, :, text_queries, :]
                text_correction = correction[:, :, text_queries, :]
                old_distribution = F.softmax(
                    original_visual[:, :, text_queries, :],
                    dim=-1,
                    dtype=torch.float32,
                )
                new_distribution = F.softmax(
                    redistributed_visual[:, :, text_queries, :],
                    dim=-1,
                    dtype=torch.float32,
                )
                preserved_error = (
                    torch.logsumexp(
                        redistributed_visual[:, :, text_queries, :],
                        dim=-1,
                    )
                    - torch.logsumexp(
                        original_visual[:, :, text_queries, :],
                        dim=-1,
                    )
                ).abs()
                self._visual_selector_last_stats = {
                    "delta_mean": float(text_delta.mean().item()),
                    "delta_std": float(text_delta.std(unbiased=False).item()),
                    "delta_min": float(text_delta.min().item()),
                    "delta_max": float(text_delta.max().item()),
                    "within_visual_delta_std": float(
                        text_delta.std(dim=-1, unbiased=False).mean().item()
                    ),
                    "correction_mean": float(text_correction.mean().item()),
                    "visual_distribution_l1": float(
                        (new_distribution - old_distribution).abs().sum(dim=-1).mean().item()
                    ),
                    "visual_logsumexp_max_abs_error": float(preserved_error.max().item()),
                }

    attention_weights = F.softmax(
        attention_scores,
        dim=-1,
        dtype=torch.float32,
    ).to(query_states.dtype)
    if selector_applied:
        with torch.no_grad():
            visual_mass = attention_weights[:, :, text_queries, :visual_key_count].sum(dim=-1)
            self._visual_selector_last_stats["visual_attention_mass"] = float(
                visual_mass.mean().item()
            )
    attention_weights = F.dropout(
        attention_weights,
        p=0.0 if not self.training else self.attention_dropout,
        training=self.training,
    )
    attention_output = torch.matmul(attention_weights, value_states)
    attention_output = attention_output.transpose(1, 2).contiguous()
    attention_output = attention_output.reshape(*input_shape, -1).contiguous()
    return self.o_proj(attention_output), None


def install_visual_token_selector(
    qwen,
    mode,
    num_visual_tokens=64,
    max_bias=2.0,
    selector_rank=16,
):
    if mode not in VALID_SELECTOR_MODES:
        raise ValueError(f"Unknown visual selector mode: {mode}")
    if selector_rank <= 0:
        raise ValueError("selector_rank must be positive")

    qwen.config._attn_implementation = "eager"
    layers = qwen.model.layers
    for layer in layers:
        attention = layer.self_attn
        if not hasattr(attention, "_visual_selector_original_forward"):
            attention._visual_selector_original_forward = attention.forward
        attention._visual_selector_mode = mode
        attention._visual_selector_num_tokens = int(num_visual_tokens)
        attention._visual_selector_max_bias = float(max_bias)
        attention._visual_selector_rank = int(selector_rank)
        attention._visual_selector_last_stats = None

        if mode == "selector":
            parameter_shape = (
                attention.config.num_attention_heads,
                attention.head_dim,
                selector_rank,
            )
            attention.register_parameter(
                "visual_selector_query",
                nn.Parameter(torch.empty(
                    parameter_shape,
                    device=attention.q_proj.weight.device,
                    dtype=torch.float32,
                )),
            )
            attention.register_parameter(
                "visual_selector_key",
                nn.Parameter(torch.empty(
                    parameter_shape,
                    device=attention.q_proj.weight.device,
                    dtype=torch.float32,
                )),
            )
            attention.register_parameter(
                "visual_selector_gain",
                nn.Parameter(
                    torch.zeros(
                        attention.config.num_attention_heads,
                        device=attention.q_proj.weight.device,
                        dtype=torch.float32,
                    )
                ),
            )
            nn.init.normal_(
                attention.visual_selector_query,
                mean=0.0,
                std=attention.head_dim ** -0.5,
            )
            nn.init.normal_(
                attention.visual_selector_key,
                mean=0.0,
                std=attention.head_dim ** -0.5,
            )
        attention.forward = MethodType(_visual_selector_attention_forward, attention)

    return len(layers)


class ArkQwenVisualSelectorForCausalLM(ArkQwenOfficialBaseline):
    def __init__(
        self,
        *args,
        visual_selector_mode="none",
        visual_selector_max_bias=2.0,
        visual_selector_rank=16,
        independent_visual_batch=True,
        **kwargs,
    ):
        if visual_selector_mode not in VALID_SELECTOR_MODES:
            raise ValueError(f"Unknown visual selector mode: {visual_selector_mode}")
        self.visual_selector_mode = visual_selector_mode
        self.visual_selector_max_bias = float(visual_selector_max_bias)
        self.visual_selector_rank = int(visual_selector_rank)
        self.independent_visual_batch = bool(independent_visual_batch)
        super().__init__(*args, **kwargs)

    def _load_qwen(self):
        super()._load_qwen()
        install_visual_token_selector(
            self._qwen,
            mode=self.visual_selector_mode,
            num_visual_tokens=self.num_visual_tokens,
            max_bias=self.visual_selector_max_bias,
            selector_rank=self.visual_selector_rank,
        )
        for name, parameter in self._qwen.named_parameters():
            parameter.requires_grad = "visual_selector_" in name
        self._qwen.eval()

    def encode_visual(self, pixel_values, ablation=None, return_intermediates=False):
        if (
            not self.independent_visual_batch
            or pixel_values.shape[0] <= 1
            or return_intermediates
        ):
            return super().encode_visual(
                pixel_values,
                ablation=ablation,
                return_intermediates=return_intermediates,
            )
        projected = []
        clinical = []
        for sample_index in range(pixel_values.shape[0]):
            sample_projected, sample_clinical = super().encode_visual(
                pixel_values[sample_index : sample_index + 1],
                ablation=ablation,
                return_intermediates=False,
            )
            projected.append(sample_projected)
            clinical.append(sample_clinical)
        return torch.cat(projected, dim=0), torch.cat(clinical, dim=0)

    def visual_selector_named_parameters(self):
        if self._qwen is None:
            _ = self.qwen
        for name, parameter in self._qwen.named_parameters():
            if "visual_selector_" in name:
                yield name, parameter

    def bridge_named_parameters(self):
        modules = {
            "region_adapter": self.region_adapter,
            "spatial_position": self.spatial_position,
            "perceiver": self.perceiver,
            "vision_projector": self.vision_projector,
        }
        for module_name, module in modules.items():
            for name, parameter in module.named_parameters():
                yield f"{module_name}.{name}", parameter

    def experiment_named_parameters(self):
        yield from self.bridge_named_parameters()
        yield from self.visual_selector_named_parameters()

    def experiment_parameters(self):
        return (
            parameter
            for _, parameter in self.experiment_named_parameters()
            if parameter.requires_grad
        )

    def trainable_parameters(self):
        return self.experiment_parameters()

    def trainable_modules(self):
        return nn.ModuleList(
            [
                self.region_adapter,
                self.spatial_position,
                self.perceiver,
                self.vision_projector,
            ]
        )

    def visual_selector_state_dict(self):
        return {
            name: parameter.detach().cpu()
            for name, parameter in self.visual_selector_named_parameters()
        }

    def trainable_state_dict(self):
        state = super().trainable_state_dict()
        state["visual_selector"] = self.visual_selector_state_dict()
        state["visual_selector_config"] = {
            "mode": self.visual_selector_mode,
            "max_bias": self.visual_selector_max_bias,
            "rank": self.visual_selector_rank,
            "num_visual_tokens": self.num_visual_tokens,
            "independent_visual_batch": self.independent_visual_batch,
        }
        return state

    def load_trainable_state_dict(self, state_dict):
        super().load_trainable_state_dict(state_dict)
        saved_config = state_dict.get("visual_selector_config")
        if saved_config is not None and saved_config.get("mode") != self.visual_selector_mode:
            raise ValueError(
                "Visual gate mode mismatch: "
                f"checkpoint={saved_config.get('mode')} model={self.visual_selector_mode}"
            )
        if (
            saved_config is not None
            and int(saved_config.get("rank", self.visual_selector_rank))
            != self.visual_selector_rank
        ):
            raise ValueError(
                "Visual selector rank mismatch: "
                f"checkpoint={saved_config.get('rank')} model={self.visual_selector_rank}"
            )
        selector_state = state_dict.get("visual_selector", {})
        if selector_state:
            current = dict(self.visual_selector_named_parameters())
            missing = sorted(set(current) - set(selector_state))
            unexpected = sorted(set(selector_state) - set(current))
            if missing or unexpected:
                raise RuntimeError(
                    f"Visual selector state mismatch; missing={missing}, unexpected={unexpected}"
                )
            with torch.no_grad():
                for name, parameter in current.items():
                    parameter.copy_(selector_state[name].to(parameter.device, parameter.dtype))

    def selector_statistics(self):
        rows = []
        if self._qwen is None:
            return rows
        for layer_index, layer in enumerate(self._qwen.model.layers):
            stats = getattr(layer.self_attn, "_visual_selector_last_stats", None)
            if stats is not None:
                rows.append({"layer": layer_index, **stats})
        return rows
