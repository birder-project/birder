from collections.abc import Callable
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from birder.layers.ffn import FFN


class MultiHeadAttentionPool(nn.Module):
    """
    Adapted from:
    https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/attention_pool.py#L12
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_dim: Optional[int],
        qkv_bias: bool,
        latent_len: int = 1,
        norm_eps: float = 1e-5,
        activation_layer: Callable[..., nn.Module] = nn.GELU,
        qk_norm: bool = False,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        proj: bool = True,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.latent_len = latent_len
        self.latent = nn.Parameter(torch.zeros(1, self.latent_len, dim))

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        if qk_norm is True:
            self.q_norm = norm_layer(self.head_dim, eps=norm_eps)
            self.k_norm = norm_layer(self.head_dim, eps=norm_eps)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

        if proj is True:
            self.proj = nn.Linear(dim, dim)
        else:
            self.proj = nn.Identity()

        if mlp_dim is not None:
            self.norm = norm_layer(dim, eps=norm_eps)
            self.mlp: Optional[FFN] = FFN(dim, mlp_dim, act_layer=activation_layer)
        else:
            self.norm = nn.Identity()
            self.mlp = None

        # Weight initialization
        nn.init.trunc_normal_(self.latent, std=dim**-0.5)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, C = x.size()

        q_latent = self.latent.expand(B, self.latent_len, -1)
        q = self.q(q_latent).reshape(B, self.latent_len, self.num_heads, self.head_dim).transpose(1, 2)

        kv = self.kv(x).reshape(B, N, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)
        q = self.q_norm(q)
        k = self.k_norm(k)

        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scale)
        x = x.transpose(1, 2).reshape(B, self.latent_len, C)
        x = self.proj(x)
        if self.mlp is not None:
            x = x + self.mlp(self.norm(x))

        return x


class EfficientProbing(nn.Module):
    """
    Paper: "Attention, Please! Revisiting Attentive Probing Through the Lens of Efficiency",
    https://arxiv.org/abs/2506.10178

    Adapted from: https://github.com/billpsomas/efficient-probing/blob/master/poolings/ep.py
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_dim: Optional[int],  # pylint: disable=unused-argument
        qkv_bias: bool,
        latent_len: int = 32,
        norm_eps: float = 1e-5,  # pylint: disable=unused-argument
        activation_layer: Callable[..., nn.Module] = nn.GELU,  # pylint: disable=unused-argument
        qk_norm: bool = False,  # pylint: disable=unused-argument
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,  # pylint: disable=unused-argument
        proj: bool = True,  # pylint: disable=unused-argument
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        assert dim % latent_len == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.latent_len = latent_len
        self.chunk_dim = dim // self.latent_len
        self.latent = nn.Parameter(torch.randn(1, self.latent_len, dim) * 0.02)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, C = x.size()

        q = self.latent.expand(B, -1, -1).reshape(B, self.latent_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = x.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v(x).reshape(B, N, self.latent_len, self.chunk_dim).permute(0, 2, 1, 3)

        attn = torch.matmul(q * self.scale, k.transpose(-2, -1))
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn = attn.masked_fill(attn_mask.logical_not(), float("-inf"))
            else:
                attn = attn + attn_mask.to(dtype=attn.dtype)

        attn = attn.softmax(dim=-1)
        attn = attn.mean(dim=1)
        x = torch.matmul(attn.unsqueeze(2), v).reshape(B, 1, C)

        return x
