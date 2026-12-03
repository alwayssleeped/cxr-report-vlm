"""
VisualAdapter: Compresses variable-length Stage3 features into fixed-size visual tokens
and projects them into Qwen's embedding space.

Input:  [B, N, 768]    — Ark⁺ Stage3 features (N varies with input image size)
Output: [B, num_visual_tokens, qwen_hidden_dim]  — default [B, 64, 3584]

Architecture:
    [B, N, 768]
        │
    Reshape → [B, 768, H, W]   where H = W = sqrt(N)
        │
    AdaptiveAvgPool2d → [B, 768, pool_H, pool_W]
        │
    Reshape → [B, pool_H*pool_W, 768]
        │
    Linear(768, 2048) → GELU → Linear(2048, 3584)
        │
    [B, num_visual_tokens, 3584]
"""
import math
import torch
import torch.nn as nn


class VisualAdapter(nn.Module):
    def __init__(
        self,
        input_dim=768,
        hidden_dim=2048,
        output_dim=3584,
        num_visual_tokens=64,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_visual_tokens = num_visual_tokens

        # Pool target: compress spatial grid to sqrt(num_visual_tokens) × sqrt(num_visual_tokens)
        pool_size = int(math.sqrt(num_visual_tokens))
        if pool_size * pool_size != num_visual_tokens:
            raise ValueError(
                f"num_visual_tokens ({num_visual_tokens}) must be a perfect square. "
                f"Got sqrt={math.sqrt(num_visual_tokens):.2f}"
            )
        self.pool_size = pool_size  # 8 for 64 tokens

        self.pool = nn.AdaptiveAvgPool2d((pool_size, pool_size))

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        """
        Args:
            x: [B, N, 768]  — Ark⁺ Stage3 features

        Returns:
            visual_tokens: [B, num_visual_tokens, output_dim]
        """
        B, N, C = x.shape
        if C != self.input_dim:
            raise ValueError(
                f"VisualAdapter expects input_dim={self.input_dim}, got {C}"
            )

        # Compute spatial grid dimensions: N = H * W, H == W for square feature maps
        H = W = int(math.sqrt(N))
        if H * W != N:
            raise ValueError(
                f"Token count N={N} is not a perfect square. "
                f"Cannot reshape to square spatial grid. "
                f"sqrt(N)={math.sqrt(N):.2f}"
            )

        # [B, N, C] → [B, C, H, W]
        x = x.transpose(1, 2).reshape(B, C, H, W)

        # Adaptive pooling → [B, C, pool_H, pool_W]
        x = self.pool(x)  # [B, 768, 8, 8]

        # [B, C, pool_H, pool_W] → [B, pool_H*pool_W, C]
        x = x.flatten(2).transpose(1, 2)  # [B, 64, 768]

        # MLP projection → [B, num_visual_tokens, output_dim]
        x = self.mlp(x)  # [B, 64, 3584]

        return x


def count_parameters(module):
    """Return (trainable, total) parameter counts for a module."""
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for p in module.parameters())
    return trainable, total
