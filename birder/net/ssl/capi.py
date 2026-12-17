"""
CAPI, adapted from
https://github.com/facebookresearch/capi/blob/main/model.py

Paper "Cluster and Predict Latent Patches for Improved Masked Image Modeling",
https://arxiv.org/abs/2502.08769

Changes from original:
* Replaced decoder RoPE with simple sin-cos embedding
* Added optional SinkhornQueue to improve stability when using smaller batch sizes
"""

# Reference license: Apache-2.0

from typing import Any
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from torchvision.ops import MLP
from torchvision.ops import StochasticDepth

from birder.common import training_utils
from birder.layers.moe import MoETrainingOutputType
from birder.net.base import MaskedTokenOmissionMixin
from birder.net.base import PreTrainEncoder
from birder.net.base import pos_embedding_sin_cos_2d
from birder.net.ssl.base import SSLBaseNet

exp_max_values = {
    torch.float16: 0,
    torch.float32: 50,
    torch.float64: 50,
    torch.bfloat16: 50,
}


def stable_exp_(M: torch.Tensor) -> torch.Tensor:
    shift = M.max(dim=-2, keepdim=True).values
    if training_utils.is_dist_available_and_initialized() is True:
        torch.distributed.all_reduce(shift, torch.distributed.ReduceOp.MAX)

    M += exp_max_values[M.dtype] - shift
    M.exp_()

    return M


def reduced_sum(*args: Any, **kwargs: Any) -> torch.Tensor:
    summed = torch.sum(*args, **kwargs)
    if training_utils.is_dist_available_and_initialized() is True:
        torch.distributed.all_reduce(summed)

    return summed


@torch.no_grad()  # type: ignore[untyped-decorator]
def sinkhorn_knopp_(M: torch.Tensor, temp: float, n_iterations: int, eps: float = 1e-8) -> torch.Tensor:
    M /= temp
    stable_exp_(M)
    for _ in range(n_iterations):
        M /= reduced_sum(M, dim=-2, keepdim=True) + eps
        M /= torch.sum(M, dim=-1, keepdim=True) + eps

    return M


def resize_sinkhorn_queue_state(module: nn.Module, state_dict: dict[str, Any], prefix: str, *_args: Any) -> None:
    queue_key = prefix + "queue"
    queue_ptr_key = prefix + "queue_ptr"
    queue_full_key = prefix + "queue_full"
    if queue_key not in state_dict or queue_ptr_key not in state_dict or queue_full_key not in state_dict:
        return

    # Position wise queues are (seq_len, queue_size, dim), view the queue dimension first
    queue_dim = 1 if module.position_wise is True else 0
    queue: torch.Tensor = state_dict[queue_key]
    saved_queue = queue.movedim(queue_dim, 0)
    if saved_queue.size(0) == module.queue_size:
        return
    if saved_queue.size()[1:] != module.queue.movedim(queue_dim, 0).size()[1:]:
        return

    queue_ptr = int(state_dict[queue_ptr_key].item())
    num_saved = saved_queue.size(0) if bool(state_dict[queue_full_key].item()) is True else queue_ptr
    num_entries = min(num_saved, module.queue_size)

    # Copy the most recent entries (ending just before queue_ptr) in chronological order
    resized_shape = list(queue.size())
    resized_shape[queue_dim] = module.queue_size
    resized_queue = queue.new_zeros(resized_shape)
    resized_view = resized_queue.movedim(queue_dim, 0)
    start = queue_ptr - num_entries
    if start >= 0:
        resized_view[:num_entries] = saved_queue[start:queue_ptr]
    else:
        # Wrapped, the older part sits at the end of the saved queue
        resized_view[:-start] = saved_queue[start:]
        resized_view[-start:num_entries] = saved_queue[:queue_ptr]

    state_dict[queue_key] = resized_queue
    state_dict[queue_ptr_key] = torch.full_like(state_dict[queue_ptr_key], num_entries % module.queue_size)
    state_dict[queue_full_key] = torch.full_like(state_dict[queue_full_key], num_entries == module.queue_size)


class SinkhornQueue(nn.Module):
    """
    Per-process queue of past teacher outputs for the Sinkhorn-Knopp normalization

    The queue is stored in module buffers. In distributed training with buffer broadcasting
    (DDP broadcast_buffers or the FSDP per-step buffer broadcast), rank 0's queue overwrites
    the queues of the other ranks at every broadcast. The global normalization then repeats
    rank 0's history once per rank, and the whole queue is transferred at each broadcast.
    Disable buffer broadcasting to keep per-process queues.
    """

    def __init__(self, queue_size: int, position_wise: bool, dim: int, seq_len: Optional[int] = None) -> None:
        super().__init__()
        self.queue_size = queue_size
        self.position_wise = position_wise
        self.active = True
        if self.position_wise is True:
            assert seq_len is not None, "seq_len is required when position_wise is True"

            self.queue = nn.Buffer(torch.empty(seq_len, queue_size, dim))
        else:
            self.queue = nn.Buffer(torch.empty(queue_size, dim))

        # This queue is updated inside OnlineClustering.forward(), which can be compiled
        # Keep its mutable ring state in device buffers because Python scalar attributes would
        # guard on each pointer value and trigger recompiles
        self.queue_ptr = nn.Buffer(torch.zeros(1, dtype=torch.long))
        self.queue_full = nn.Buffer(torch.zeros(1, dtype=torch.bool))
        self.register_load_state_dict_pre_hook(resize_sinkhorn_queue_state)

    def set_active(self, active: bool) -> None:
        self.active = active

    def adjust_size(self, seq_len: int) -> None:
        if self.position_wise is False:
            return

        self.queue = nn.Buffer(
            torch.empty(
                seq_len,
                self.queue_size,
                self.queue.size(-1),
                dtype=self.queue.dtype,
                device=self.queue.device,
            )
        )
        self.queue_ptr.zero_()
        self.queue_full.zero_()

    def get(self) -> Optional[torch.Tensor]:
        if self.active is False:
            return None
        if self.queue_full.item() is False:
            return None

        return self.queue

    @torch.no_grad()  # type: ignore[untyped-decorator]
    def forward(self, values: torch.Tensor) -> None:
        if self.active is False:
            return
        if values.numel() == 0:
            return

        if self.position_wise is True:
            # values shape: (seq_len, B, dim)
            if values.dim() != 3:
                raise ValueError("SinkhornQueue in position wise mode expects a 3D tensor")

            batch_size = values.size(1)

            values = values.detach()
            if batch_size >= self.queue_size:
                self.queue.copy_(values[:, -self.queue_size :, :])
                self.queue_ptr.zero_()
                self.queue_full.fill_(True)
                return

            ptr = self.queue_ptr.item()
            end = ptr + batch_size
            if end <= self.queue_size:
                self.queue[:, ptr:end, :].copy_(values)
            else:
                first = self.queue_size - ptr
                self.queue[:, ptr:, :].copy_(values[:, :first, :])
                self.queue[:, : end - self.queue_size, :].copy_(values[:, first:, :])

            self.queue_ptr.fill_(end % self.queue_size)
            if end >= self.queue_size:
                self.queue_full.fill_(True)

        else:
            # values shape: (N, dim) - 2D
            if values.dim() != 2:
                raise ValueError("SinkhornQueue in non-position wise mode expects a 2D tensor")

            values = values.detach()
            if values.size(0) >= self.queue_size:
                self.queue.copy_(values[-self.queue_size :])
                self.queue_ptr.zero_()
                self.queue_full.fill_(True)
                return

            ptr = self.queue_ptr.item()
            end = ptr + values.size(0)
            if end <= self.queue_size:
                self.queue[ptr:end].copy_(values)
            else:
                first = self.queue_size - ptr
                self.queue[ptr:].copy_(values[:first])
                self.queue[: end - self.queue_size].copy_(values[first:])

            self.queue_ptr.fill_(end % self.queue_size)
            if end >= self.queue_size:
                self.queue_full.fill_(True)


class OnlineClustering(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        bias: bool,
        n_sk_iter: int,
        target_temp: float,
        pred_temp: float,
        position_wise_sk: bool = True,
        queue_size: Optional[int] = None,
        seq_len: Optional[int] = None,
    ):
        super().__init__()
        self.n_sk_iter = n_sk_iter
        self.target_temp = target_temp
        self.pred_temp = pred_temp
        self.position_wise_sk = position_wise_sk
        self.layer = nn.Linear(in_dim, out_dim, bias=bias)
        if queue_size is None:
            self.sinkhorn_queue = None
        else:
            self.sinkhorn_queue = SinkhornQueue(
                queue_size, position_wise=position_wise_sk, dim=out_dim, seq_len=seq_len
            )

        # Weight initialization
        nn.init.normal_(self.layer.weight, std=1.0)
        if bias is True:
            nn.init.zeros_(self.layer.bias)

    def set_queue_active(self, active: bool) -> None:
        if self.sinkhorn_queue is not None:
            self.sinkhorn_queue.set_active(active)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_n = F.normalize(x, dim=-1, p=2, eps=1e-7)
        logits = self.layer(x_n)

        current_logits = logits
        if self.position_wise_sk is False:
            sk_in = logits.flatten(0, -2)
        else:
            sk_in = logits

        # Concatenate with queue if available
        queue = None
        if self.sinkhorn_queue is not None:
            queue = self.sinkhorn_queue.get()

        if queue is not None:
            # NOTE: Concat created a new tensor, can modify in-place
            if self.position_wise_sk is True:
                # sk_in: (seq_len, B, dim)
                sk_in = torch.concat([sk_in, queue], dim=1)
            else:
                # sk_in: (N, dim)
                sk_in = torch.concat([sk_in, queue], dim=0)
        else:
            sk_in = sk_in.clone()

        assignments = sinkhorn_knopp_(sk_in.detach(), self.target_temp, n_iterations=self.n_sk_iter)

        # Slice out only current batch assignments
        if queue is not None:
            if self.position_wise_sk is True:
                assignments = assignments[:, : current_logits.size(1), :]
            else:
                original_size = current_logits.size(0) * current_logits.size(1)
                assignments = assignments[:original_size]

        if self.position_wise_sk is False:
            assignments = assignments.unflatten(0, logits.shape[:-1])

        # Update queue with current logits
        if self.sinkhorn_queue is not None:
            if self.position_wise_sk is True:
                self.sinkhorn_queue(current_logits.detach())
            else:
                self.sinkhorn_queue(current_logits.flatten(0, -2).detach())

        tgt = assignments.flatten(0, -2).float()
        pred = logits.flatten(0, -2).float()
        loss = -torch.sum(tgt * F.log_softmax(pred / self.pred_temp, dim=-1), dim=-1).mean()

        return (assignments.detach(), loss)


class L2NormLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.last_layer = nn.utils.parametrizations.weight_norm(nn.Linear(in_dim, out_dim, bias=False))
        self.last_layer.parametrizations.weight.original0.data.fill_(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eps = 1e-6 if x.dtype == torch.float16 else 1e-12
        x = F.normalize(x, dim=-1, p=2, eps=eps)
        return self.last_layer(x)


class CrossAttention(nn.Module):
    def __init__(self, encoder_dim: int, decoder_dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = decoder_dim // num_heads
        self.scale = head_dim**-0.5
        self.q = nn.Linear(decoder_dim, decoder_dim, bias=False)
        self.kv = nn.Linear(encoder_dim, decoder_dim * 2, bias=False)
        self.proj = nn.Linear(decoder_dim, decoder_dim, bias=False)

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        B, N, C = tgt.size()
        n_kv = memory.size(1)
        q = self.q(tgt).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        kv = self.kv(memory).reshape(B, n_kv, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)

        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        x = attn.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)

        return x


class CrossAttentionBlock(nn.Module):
    def __init__(
        self, encoder_dim: int, decoder_dim: int, num_heads: int, mlp_ratio: float, drop_path_rate: float
    ) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(decoder_dim, eps=1e-5)
        self.cross_attn = CrossAttention(encoder_dim, decoder_dim, num_heads=num_heads)
        self.norm2 = nn.RMSNorm(decoder_dim, eps=1e-5)
        self.mlp = MLP(decoder_dim, [int(decoder_dim * mlp_ratio), decoder_dim], activation_layer=nn.GELU, bias=False)
        self.drop_path = StochasticDepth(drop_path_rate, mode="row")

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        x = tgt + self.drop_path(self.cross_attn(self.norm1(tgt), memory))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class Decoder(nn.Module):
    def __init__(
        self, input_size: tuple[int, int], embed_dim: int, decoder_dim: int, depth: int, drop_path_rate: float
    ) -> None:
        super().__init__()

        encoder_dim = embed_dim
        decoder_embed_dim = decoder_dim
        decoder_depth = depth
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

        # Fixed sin-cos embedding
        pos_embedding = pos_embedding_sin_cos_2d(
            h=input_size[0],
            w=input_size[1],
            dim=decoder_embed_dim,
            num_special_tokens=0,
        ).unsqueeze(0)
        self.decoder_pos_embed = nn.Buffer(pos_embedding)

        self.decoder_layers = nn.ModuleList()
        for _ in range(decoder_depth):
            self.decoder_layers.append(
                CrossAttentionBlock(
                    encoder_dim, decoder_embed_dim, num_heads=16, mlp_ratio=4.0, drop_path_rate=drop_path_rate
                )
            )

        self.decoder_norm = nn.RMSNorm(decoder_embed_dim, eps=1e-5, elementwise_affine=False)
        self.grad_checkpointing = False
        self.grad_checkpointing_preserve_rng_state = True
        self.grad_checkpointing_use_reentrant = False

        # Weight initialization
        nn.init.normal_(self.mask_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(m, (nn.LayerNorm, nn.RMSNorm)) and m.elementwise_affine is True:
                nn.init.ones_(m.weight)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.zeros_(m.bias)

    def mask_tokens_grid(self, ids_predict: torch.Tensor) -> torch.Tensor:
        B = ids_predict.size(0)
        pos_embed = self.decoder_pos_embed.expand(B, -1, -1)
        gather_indices = ids_predict.unsqueeze(-1).expand(-1, -1, self.mask_token.size(-1))
        x = torch.gather(pos_embed, dim=1, index=gather_indices)
        x = x.to(self.mask_token.dtype) + self.mask_token

        return x

    def adjust_size(self, input_size: tuple[int, int]) -> None:
        pos_embedding = pos_embedding_sin_cos_2d(
            h=input_size[0],
            w=input_size[1],
            dim=self.mask_token.size(-1),
            num_special_tokens=0,
            device=self.decoder_pos_embed.device,
        ).unsqueeze(0)
        self.decoder_pos_embed = nn.Buffer(pos_embedding.to(dtype=self.decoder_pos_embed.dtype))

    def set_grad_checkpointing(
        self, enable: bool = True, *, preserve_rng_state: bool = True, use_reentrant: bool = False
    ) -> None:
        self.grad_checkpointing = enable
        self.grad_checkpointing_preserve_rng_state = preserve_rng_state
        self.grad_checkpointing_use_reentrant = use_reentrant

    def forward(self, memory: torch.Tensor, ids_predict: torch.Tensor) -> torch.Tensor:
        x = self.mask_tokens_grid(ids_predict)

        for _, layer in enumerate(self.decoder_layers):
            if self.grad_checkpointing is True and torch.is_grad_enabled() is True and not torch.jit.is_scripting():
                x = checkpoint(
                    layer,
                    x,
                    memory,
                    use_reentrant=self.grad_checkpointing_use_reentrant,
                    preserve_rng_state=self.grad_checkpointing_preserve_rng_state,
                )
            else:
                x = layer(x, memory)

        x = self.decoder_norm(x)

        return x


class CAPIStudent(SSLBaseNet):
    def __init__(
        self,
        backbone: PreTrainEncoder,
        *,
        config: Optional[dict[str, Any]] = None,
        size: Optional[tuple[int, int]] = None,
    ) -> None:
        super().__init__(backbone, config=config, size=size)
        assert self.config is not None, "must set config"
        assert isinstance(self.backbone, MaskedTokenOmissionMixin)

        decoder_layers: int = self.config["decoder_layers"]
        decoder_dim: int = self.config["decoder_dim"]
        decoder_drop_path_rate: float = self.config["decoder_drop_path_rate"]
        num_clusters: int = self.config["num_clusters"]

        input_size = (self.size[0] // self.backbone.max_stride, self.size[1] // self.backbone.max_stride)
        self.seq_len = input_size[0] * input_size[1]

        self.decoder = Decoder(
            input_size, self.backbone.feature_dim, decoder_dim, decoder_layers, drop_path_rate=decoder_drop_path_rate
        )
        self.head = L2NormLinear(decoder_dim, num_clusters)

    def adjust_size(self, new_size: tuple[int, int]) -> None:
        if new_size == self.size:
            return

        self.backbone.adjust_size(new_size)
        self.size = new_size
        input_size = (self.size[0] // self.backbone.max_stride, self.size[1] // self.backbone.max_stride)
        self.seq_len = input_size[0] * input_size[1]
        self.decoder.adjust_size(input_size)

    def set_grad_checkpointing(
        self,
        enable: bool = True,
        *,
        segments: Optional[int] = None,
        preserve_rng_state: bool = True,
        use_reentrant: bool = False,
    ) -> None:
        self.backbone.set_grad_checkpointing(
            enable=enable, segments=segments, preserve_rng_state=preserve_rng_state, use_reentrant=use_reentrant
        )
        self.decoder.set_grad_checkpointing(
            enable=enable, preserve_rng_state=preserve_rng_state, use_reentrant=use_reentrant
        )

    def forward(  # type: ignore[override]  # pylint: disable=arguments-differ
        self,
        x: torch.Tensor,
        ids_keep: torch.Tensor,
        ids_predict: torch.Tensor,
        *,
        return_moe_training_output: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, MoETrainingOutputType]:
        if return_moe_training_output is True:
            out = self.backbone.masked_encoding_omission(x, ids_keep, return_moe_training_output=True)
        else:
            out = self.backbone.masked_encoding_omission(x, ids_keep)

        x = out["tokens"]

        x = self.decoder(x, ids_predict)
        x = self.head(x.flatten(0, 1))

        if "moe_training_output" in out:
            return (x, out["moe_training_output"])

        return x


class CAPITeacher(SSLBaseNet):
    def __init__(
        self,
        backbone: PreTrainEncoder,
        *,
        config: Optional[dict[str, Any]] = None,
        size: Optional[tuple[int, int]] = None,
    ) -> None:
        super().__init__(backbone, config=config, size=size)
        assert self.config is not None, "must set config"
        assert isinstance(self.backbone, MaskedTokenOmissionMixin)

        num_clusters: int = self.config["num_clusters"]
        bias: bool = self.config["bias"]
        n_sk_iter: int = self.config["n_sk_iter"]
        target_temp: float = self.config["target_temp"]
        pred_temp: float = self.config["pred_temp"]
        sk_mode: str = self.config["sk_mode"]
        queue_size: Optional[int] = self.config.get("queue_size", None)

        queue_seq_len: Optional[int] = None
        if sk_mode == "position-wise" and queue_size is not None:
            input_size = (self.size[0] // self.backbone.max_stride, self.size[1] // self.backbone.max_stride)
            queue_seq_len = input_size[0] * input_size[1]

        self.head = OnlineClustering(
            self.backbone.feature_dim,
            num_clusters,
            bias=bias,
            n_sk_iter=n_sk_iter,
            target_temp=target_temp,
            pred_temp=pred_temp,
            position_wise_sk=sk_mode == "position-wise",
            queue_size=queue_size,
            seq_len=queue_seq_len,
        )

    def adjust_size(self, new_size: tuple[int, int]) -> None:
        if new_size == self.size:
            return

        self.backbone.adjust_size(new_size)
        self.size = new_size
        if self.head.sinkhorn_queue is not None:
            input_size = (self.size[0] // self.backbone.max_stride, self.size[1] // self.backbone.max_stride)
            self.head.sinkhorn_queue.adjust_size(input_size[0] * input_size[1])

    def forward(  # type: ignore[override]  # pylint: disable=arguments-differ
        self, x: torch.Tensor, ids_keep: Optional[torch.Tensor], ids_predict: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = x.size(0)

        with torch.no_grad():
            x = self.backbone.masked_encoding_omission(x, ids_keep)["tokens"]

        x = self.backbone.flatten_features(x, include_special_tokens=False)
        assignments, clustering_loss = self.head(x.transpose(0, 1))

        assignments = assignments.detach().transpose(0, 1)
        row_indices = torch.arange(B).unsqueeze(1).expand_as(ids_predict)
        selected_assignments = assignments[row_indices, ids_predict]
        selected_assignments = selected_assignments.flatten(0, 1)

        return (selected_assignments, clustering_loss)
