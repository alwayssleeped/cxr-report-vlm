"""Ark-Qwen with trainable LoRA adapters in the frozen Qwen attention layers."""

import math
from collections import OrderedDict
from itertools import chain

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.ark_qwen import ArkQwenForCausalLM as FrozenArkQwenForCausalLM


class LoRALinear(nn.Module):
    def __init__(self, base_layer, rank, alpha, dropout):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError("LoRALinear requires an nn.Linear base layer")
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")

        self.base_layer = base_layer
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.lora_dropout = nn.Dropout(float(dropout))
        self.lora_A = nn.Parameter(
            torch.empty(
                self.rank,
                base_layer.in_features,
                dtype=torch.float32,
                device=base_layer.weight.device,
            )
        )
        self.lora_B = nn.Parameter(
            torch.zeros(
                base_layer.out_features,
                self.rank,
                dtype=torch.float32,
                device=base_layer.weight.device,
            )
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        for parameter in self.base_layer.parameters():
            parameter.requires_grad = False

    def forward(self, inputs):
        base_output = self.base_layer(inputs)
        lora_inputs = self.lora_dropout(inputs).to(self.lora_A.dtype)
        lora_output = F.linear(F.linear(lora_inputs, self.lora_A), self.lora_B)
        return base_output + lora_output.to(base_output.dtype) * self.scaling


class ArkQwenForCausalLM(FrozenArkQwenForCausalLM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.qwen_lora_config = None
        self._qwen_lora_module_names = []

    @staticmethod
    def _resolve_parent(root, dotted_name):
        parts = dotted_name.split(".")
        parent = root
        for part in parts[:-1]:
            parent = getattr(parent, part)
        return parent, parts[-1]

    def enable_qwen_lora(
        self,
        rank=16,
        alpha=32,
        dropout=0.05,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
    ):
        if self.qwen_lora_config is not None:
            requested = {
                "rank": int(rank),
                "alpha": float(alpha),
                "dropout": float(dropout),
                "target_modules": list(target_modules),
            }
            if requested != self.qwen_lora_config:
                raise ValueError(
                    f"LoRA is already configured as {self.qwen_lora_config}, "
                    f"not {requested}"
                )
            return

        target_modules = tuple(target_modules)
        replacements = []
        for name, module in self.qwen.named_modules():
            if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in target_modules:
                replacements.append((name, module))
        if not replacements:
            raise RuntimeError(
                f"No Qwen linear layers matched targets: {target_modules}"
            )

        for name, module in replacements:
            parent, child_name = self._resolve_parent(self.qwen, name)
            setattr(
                parent,
                child_name,
                LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout),
            )

        self._qwen_lora_module_names = [name for name, _ in replacements]
        self.qwen_lora_config = {
            "rank": int(rank),
            "alpha": float(alpha),
            "dropout": float(dropout),
            "target_modules": list(target_modules),
        }
        print(
            "[ArkQwenLoRA] Injected "
            f"{len(replacements)} adapters into {', '.join(target_modules)} "
            f"(r={rank}, alpha={alpha}, dropout={dropout})."
        )

    def train(self, mode=True):
        super().train(mode)
        if self._qwen is not None and self.qwen_lora_config is not None:
            for module in self._qwen.modules():
                if isinstance(module, LoRALinear):
                    module.training = mode
                    module.base_layer.eval()
                    module.lora_dropout.train(mode)
        return self

    def bridge_parameters(self):
        return super().trainable_parameters()

    def lora_parameters(self):
        parameters = chain.from_iterable(
            (module.lora_A, module.lora_B)
            for module in self.qwen.modules()
            if isinstance(module, LoRALinear)
        )
        return (parameter for parameter in parameters if parameter.requires_grad)

    def qwen_base_parameters(self):
        lora_parameter_ids = {id(parameter) for parameter in self.lora_parameters()}
        return (
            parameter
            for parameter in self.qwen.parameters()
            if id(parameter) not in lora_parameter_ids
        )

    def trainable_parameters(self):
        return chain(self.bridge_parameters(), self.lora_parameters())

    def lora_state_dict(self):
        state = OrderedDict()
        for name, module in self.qwen.named_modules():
            if isinstance(module, LoRALinear):
                state[f"{name}.lora_A"] = module.lora_A.detach().cpu()
                state[f"{name}.lora_B"] = module.lora_B.detach().cpu()
        return state

    def load_lora_state_dict(self, state_dict):
        expected = {}
        for name, module in self.qwen.named_modules():
            if isinstance(module, LoRALinear):
                expected[f"{name}.lora_A"] = module.lora_A
                expected[f"{name}.lora_B"] = module.lora_B
        missing = sorted(set(expected) - set(state_dict))
        unexpected = sorted(set(state_dict) - set(expected))
        if missing or unexpected:
            raise RuntimeError(
                f"LoRA state mismatch: missing={missing[:5]}, "
                f"unexpected={unexpected[:5]}"
            )
        with torch.no_grad():
            for name, parameter in expected.items():
                value = state_dict[name]
                if tuple(value.shape) != tuple(parameter.shape):
                    raise RuntimeError(
                        f"LoRA shape mismatch for {name}: "
                        f"checkpoint={tuple(value.shape)}, model={tuple(parameter.shape)}"
                    )
                parameter.copy_(value.to(parameter.device, dtype=parameter.dtype))

    def trainable_state_dict(self):
        state = super().trainable_state_dict()
        if self.qwen_lora_config is not None:
            state["qwen_lora_config"] = dict(self.qwen_lora_config)
            state["qwen_lora"] = self.lora_state_dict()
        return state

    def load_trainable_state_dict(self, state_dict):
        super().load_trainable_state_dict(state_dict)
        if "qwen_lora" not in state_dict:
            return
        config = state_dict.get("qwen_lora_config")
        if config is None:
            raise KeyError("LoRA weights are present without qwen_lora_config")
        if self.qwen_lora_config is None:
            self.enable_qwen_lora(**config)
        elif config != self.qwen_lora_config:
            raise ValueError(
                f"Checkpoint LoRA config {config} does not match "
                f"model config {self.qwen_lora_config}"
            )
        self.load_lora_state_dict(state_dict["qwen_lora"])

    def parameter_report(self):
        report = super().parameter_report()
        if self.qwen_lora_config is None:
            return report
        lora_parameters = list(self.lora_parameters())
        base_parameters = list(self.qwen_base_parameters())
        report.pop("qwen", None)
        report["qwen_base"] = (
            sum(p.numel() for p in base_parameters if p.requires_grad),
            sum(p.numel() for p in base_parameters),
        )
        report["qwen_lora"] = (
            sum(p.numel() for p in lora_parameters if p.requires_grad),
            sum(p.numel() for p in lora_parameters),
        )
        return report

    def lora_training_mode_report(self):
        adapters = [
            module
            for module in self.qwen.modules()
            if isinstance(module, LoRALinear)
        ]
        return {
            "adapter_count": len(adapters),
            "adapter_training": all(module.training for module in adapters),
            "dropout_training": all(module.lora_dropout.training for module in adapters),
            "base_layers_training": any(module.base_layer.training for module in adapters),
            "qwen_root_training": self.qwen.training,
        }
