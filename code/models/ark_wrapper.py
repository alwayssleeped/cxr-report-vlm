"""
ArkWrapper: Extracts intermediate features from a frozen Ark⁺ Swin-Large backbone.

Supports return_stage={1,2,3,4} with dynamic stage detection based on channel dimension.
Stage N output channels = embed_dim * 2^(N-1):
    Stage 1: 192
    Stage 2: 384
    Stage 3: 768   ← default, feeds into VisualAdapter
    Stage 4: 1536
"""
import torch
import torch.nn as nn
import timm.models.swin_transformer as swin


class ArkWrapper(nn.Module):
    def __init__(self, ckpt_path, freeze=True):
        super().__init__()

        # Build Swin-Large-768 (same config as Ark+ pretraining)
        self.backbone = swin.SwinTransformer(
            img_size=768,
            patch_size=4,
            window_size=12,
            embed_dim=192,
            depths=(2, 2, 18, 2),
            num_heads=(6, 12, 24, 48),
        )
        self.embed_dim = self.backbone.embed_dim  # 192

        # Load Ark+ pretrained weights
        print(f"[ArkWrapper] Loading checkpoint: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        # The checkpoint was saved with key 'teacher' from Ark+ pretraining
        if "teacher" in checkpoint:
            state_dict = checkpoint["teacher"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint

        # Strip 'module.' prefix if present (from DDP training)
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

        # Remove attn_mask keys (not needed for inference)
        k_del = [k for k in state_dict if "attn_mask" in k]
        for k in k_del:
            del state_dict[k]

        # Remove head/projector keys — we only need the backbone
        head_keys = [k for k in list(state_dict.keys())
                     if "head" in k.lower() or "projector" in k.lower()]
        for k in head_keys:
            del state_dict[k]

        msg = self.backbone.load_state_dict(state_dict, strict=False)
        print(f"[ArkWrapper] Loaded — missing: {len(msg.missing_keys)}, "
              f"unexpected: {len(msg.unexpected_keys)}")

        if freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()
            print("[ArkWrapper] All backbone parameters frozen.")

    def get_all_stage_shapes(self, pixel_values):
        """
        Run a forward pass and return all intermediate stage shapes.
        Does NOT return features — only shape metadata.
        Use this once before training to record the actual Swin stage layout.

        Returns:
            list[dict]: [{stage, channels, num_tokens, h, w}, ...]
        """
        with torch.no_grad():
            x = self.backbone.patch_embed(pixel_values)
            if self.backbone.absolute_pos_embed is not None:
                x = x + self.backbone.absolute_pos_embed
            x = self.backbone.pos_drop(x)

            shapes = []
            for i, layer in enumerate(self.backbone.layers):
                x = layer(x)
                B, N, C = x.shape
                H = W = int(N ** 0.5)
                info = {
                    "stage": i + 1,
                    "shape": f"[{B}, {N}, {C}]",
                    "batch": B,
                    "num_tokens": N,
                    "channels": C,
                    "spatial": f"{H}×{W}",
                    "expected_dim_formula": f"embed_dim({self.embed_dim}) × 2^{i} = {self.embed_dim * (2 ** i)}",
                }
                shapes.append(info)
                print(f"[ArkWrapper] Stage {i+1}  {info['shape']}  "
                      f"spatial={info['spatial']}  channels={C}")

            return shapes

    def forward(self, pixel_values, return_stage=3, verbose=False):
        """
        Args:
            pixel_values: [B, 3, H, W]  input CXR images
            return_stage: 1–4, which Swin stage to return
            verbose:      if True, print all stage shapes (for debug)

        Returns:
            stage_feature: [B, N, C]  where C = embed_dim * 2^(return_stage-1)
        """
        if return_stage not in (1, 2, 3, 4):
            raise ValueError(f"return_stage must be 1–4, got {return_stage}")

        expected_dim = self.embed_dim * (2 ** (return_stage - 1))
        #   Stage 1 → 192, Stage 2 → 384, Stage 3 → 768, Stage 4 → 1536

        # Manual forward through Swin stages to inspect intermediate shapes
        x = self.backbone.patch_embed(pixel_values)
        if self.backbone.absolute_pos_embed is not None:
            x = x + self.backbone.absolute_pos_embed
        x = self.backbone.pos_drop(x)

        stage_outputs = []

        with torch.set_grad_enabled(False):
            for i, layer in enumerate(self.backbone.layers):
                x = layer(x)
                stage_num = i + 1
                stage_outputs.append((stage_num, x))
                if verbose:
                    print(f"[ArkWrapper] Stage {stage_num} output shape: {list(x.shape)}  "
                          f"(channels={x.shape[-1]})")

        # Dynamically select the stage with matching channel dimension
        for stage_num, feat in stage_outputs:
            if feat.shape[-1] == expected_dim:
                if verbose:
                    print(f"[ArkWrapper] Selected Stage {stage_num} "
                          f"(dim={feat.shape[-1]}) as return_stage={return_stage}")
                return feat

        # If no exact match, list what was available
        available = [(n, f.shape[-1]) for n, f in stage_outputs]
        raise ValueError(
            f"No stage found with dim={expected_dim}. "
            f"Available: {available}"
        )
