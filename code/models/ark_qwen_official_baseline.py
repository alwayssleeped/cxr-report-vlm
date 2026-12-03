"""Ark-Qwen baseline with four trainable bridge modules and optional Qwen LoRA."""

from itertools import chain

from models.ark_qwen_lora import ArkQwenForCausalLM as ArkQwenWithLoRA


class ArkQwenOfficialBaseline(ArkQwenWithLoRA):
    bridge_module_names = (
        "region_adapter",
        "spatial_position",
        "perceiver",
        "vision_projector",
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for parameter in self.clinical_head.parameters():
            parameter.requires_grad = False

    def bridge_modules(self):
        return [getattr(self, name) for name in self.bridge_module_names]

    def bridge_parameters(self):
        parameters = chain.from_iterable(
            module.parameters() for module in self.bridge_modules()
        )
        return (parameter for parameter in parameters if parameter.requires_grad)

    def trainable_modules(self):
        return self.bridge_modules()

    def trainable_parameters(self):
        if self.qwen_lora_config is None:
            return self.bridge_parameters()
        return chain(self.bridge_parameters(), self.lora_parameters())

    def trainable_state_dict(self):
        state = {
            name: getattr(self, name).state_dict()
            for name in self.bridge_module_names
        }
        if self.qwen_lora_config is not None:
            state["qwen_lora_config"] = dict(self.qwen_lora_config)
            state["qwen_lora"] = self.lora_state_dict()
        return state

    def load_trainable_state_dict(self, state_dict):
        missing_bridge = [
            name for name in self.bridge_module_names if name not in state_dict
        ]
        if missing_bridge:
            raise KeyError(f"Missing bridge modules: {missing_bridge}")
        for name in self.bridge_module_names:
            getattr(self, name).load_state_dict(state_dict[name])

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
