# pylint: disable=too-many-lines

import argparse
import contextlib
import json
import logging
import math
import os
import random
import re
import subprocess
import sys
from collections import deque
from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from typing import Literal
from typing import Optional
from typing import Sized
from typing import overload

import numpy as np
import torch
import torch.amp
import torch.distributed as dist
import torch.utils.data.distributed
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.distributed.tensor import DTensor
from torchvision.ops import DropBlock2d
from torchvision.ops import FrozenBatchNorm2d
from torchvision.ops import StochasticDepth

from birder.common import fs_ops
from birder.common import fsdp_utils
from birder.conf import settings
from birder.data.collators.naflex import NaFlexBatchSpec
from birder.data.transforms.classification import get_rgb_stats
from birder.data.transforms.classification import training_preset
from birder.data.transforms.naflex import training_preset as naflex_training_preset
from birder.layers import NormBase
from birder.optim import Lamb
from birder.optim import Lars
from birder.scheduler import CooldownLR
from birder.scheduler import ReciprocalSquareRootLR
from birder.version import __version__ as birder_version

logger = logging.getLogger(__name__)

OptimizerType = Literal["sgd", "rmsprop", "adam", "adamw", "nadam", "nadamw", "lamb", "lambw", "lars"]
SchedulerType = Literal["constant", "step", "multistep", "cosine", "polynomial", "reciprocal-sqrt"]
DDPCommDType = Literal["float16", "bfloat16"]

###############################################################################
# Core Utilities
###############################################################################


def set_random_seeds(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def configure_torch_compiler(args: argparse.Namespace) -> None:
    # Persist the effective values on args so it reflects the actual runtime configuration
    args.compile_recompile_limit = int(os.environ.get("COMPILE_RECOMPILE_LIMIT", args.compile_recompile_limit))
    args.compile_accumulated_recompile_limit = int(
        os.environ.get("COMPILE_ACCUMULATED_RECOMPILE_LIMIT", args.compile_accumulated_recompile_limit)
    )
    torch.compiler.config.recompile_limit = args.compile_recompile_limit
    torch.compiler.config.accumulated_recompile_limit = args.compile_accumulated_recompile_limit


###############################################################################
# Data Sampling
###############################################################################

_INDEX_CHUNK_SIZE = 65536


def _iter_shard(
    indices: torch.Tensor, rank: int, num_replicas: int, stop: int, repetitions: int = 1, start: int = 0
) -> Iterator[int]:
    """
    Yield positions [start, stop) of this rank's share of the indices

    The share is the sequence with each index repeated `repetitions` times, wrap-padded as needed,
    taking every num_replicas-th element starting at rank. It is computed in bounded chunks, so memory
    stays at the size of `indices` regardless of the number of replicas and repetitions.
    """

    period = indices.numel() * repetitions
    for chunk_start in range(start, stop, _INDEX_CHUNK_SIZE):
        positions = torch.arange(chunk_start, min(chunk_start + _INDEX_CHUNK_SIZE, stop)) * num_replicas + rank
        positions.remainder_(period).div_(repetitions, rounding_mode="floor")
        yield from indices[positions].tolist()


class RASampler(torch.utils.data.Sampler):
    """
    Sampler that restricts data loading to a subset of the dataset for distributed,
    with repeated augmentation.
    It ensures that different each augmented version of a sample will be visible to a
    different process (GPU).
    Heavily based on 'torch.utils.data.DistributedSampler'.

    This is borrowed from the TorchVision repository:
    https://github.com/pytorch/vision/blob/v0.16.2/references/classification/sampler.py

    Based on: https://arxiv.org/pdf/2105.13343.pdf
    """

    def __init__(
        self, dataset: Sized, num_replicas: int, rank: int, shuffle: bool, seed: int = 0, repetitions: int = 3
    ) -> None:
        super().__init__()
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.num_samples = int(math.ceil(len(self.dataset) * float(repetitions) / self.num_replicas))
        self.num_selected_samples = int(math.ceil(len(self.dataset) / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas
        self.shuffle = shuffle
        self.seed = seed
        self.repetitions = repetitions

    def __iter__(self) -> Iterator[int]:
        if self.shuffle is True:
            # Deterministically shuffle based on epoch
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g)
        else:
            indices = torch.arange(len(self.dataset))

        yield from _iter_shard(indices, self.rank, self.num_replicas, self.num_selected_samples, self.repetitions)

    def __len__(self) -> int:
        return self.num_selected_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


class InfiniteSamplerBase(torch.utils.data.Sampler):
    """
    Base class for infinite samplers, the stream is a sequence of passes over the dataset

    Pass k is shuffled with seed + k, so the stream is a deterministic function of the seed.
    Each pass is this rank's share of the (repeated, padded) permutation, see _iter_shard().
    Use set_start_sample() before creating the iterator to start the stream at a given position
    (e.g. when resuming training).
    """

    def __init__(
        self, dataset: Sized, shuffle: bool, seed: int, num_replicas: int = 1, rank: int = 0, repetitions: int = 1
    ) -> None:
        super().__init__()
        self.dataset = dataset
        self.shuffle = shuffle
        self.seed = seed
        self.num_replicas = num_replicas
        self.rank = rank
        self.repetitions = repetitions
        self.num_samples = int(math.ceil(len(self.dataset) * float(repetitions) / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas
        self.start_sample = 0

    def _dataset_indices(self, pass_idx: int) -> torch.Tensor:
        if self.shuffle is True:
            g = torch.Generator()
            g.manual_seed(self.seed + pass_idx)
            return torch.randperm(len(self.dataset), generator=g)

        return torch.arange(len(self.dataset))

    def __iter__(self) -> Iterator[int]:
        if self.num_samples == 0:
            return

        pass_idx, offset = divmod(self.start_sample, self.num_samples)
        while True:
            yield from _iter_shard(
                self._dataset_indices(pass_idx),
                self.rank,
                self.num_replicas,
                self.num_samples,
                self.repetitions,
                start=offset,
            )

            logger.debug(f"{type(self).__name__} finished pass {pass_idx}")
            pass_idx += 1
            offset = 0

    def __len__(self) -> int:
        return self.num_samples

    def set_start_sample(self, start_sample: int) -> None:
        """
        Set the number of samples (per rank) to skip at the start of the stream, takes effect on the next __iter__
        """

        self.start_sample = start_sample


class InfiniteSampler(InfiniteSamplerBase):
    """
    Infinite sampler that loops indefinitely over the dataset
    """

    def __init__(self, dataset: Sized, shuffle: bool, seed: int = 0) -> None:
        super().__init__(dataset, shuffle=shuffle, seed=seed)


class InfiniteDistributedSampler(InfiniteSamplerBase):
    """
    Infinite distributed sampler that keeps a continuous shuffled stream per rank
    """

    def __init__(self, dataset: Sized, num_replicas: int, rank: int, shuffle: bool, seed: int = 0) -> None:
        super().__init__(dataset, shuffle=shuffle, seed=seed, num_replicas=num_replicas, rank=rank)


class InfiniteRASampler(InfiniteSamplerBase):
    """
    Infinite version of the repeated augmentation sampler
    """

    def __init__(
        self, dataset: Sized, num_replicas: int, rank: int, shuffle: bool, seed: int = 0, repetitions: int = 3
    ) -> None:
        super().__init__(
            dataset, shuffle=shuffle, seed=seed, num_replicas=num_replicas, rank=rank, repetitions=repetitions
        )


###############################################################################
# Model Weight Averaging
###############################################################################


@torch.no_grad()  # type: ignore[untyped-decorator]
def lerp_bf16_stochastic_rounding_(
    tensors: Sequence[torch.Tensor],
    targets: Sequence[torch.Tensor],
    weight: float,
    generator: Optional[torch.Generator] = None,
    chunk_numel: int = 2**22,
) -> None:
    """
    In-place linear interpolation of bfloat16 tensors towards targets with stochastic rounding

    The interpolation is computed in float32 and rounded to bfloat16 by adding random bits below the
    bfloat16 mantissa before truncating, so each value rounds away from zero with probability equal to
    the discarded fraction. Updates far below bfloat16 resolution (e.g. an EMA with decay ~0.9999) then
    accumulate in expectation instead of rounding away.

    Tensors are flattened and processed in chunks to bound the transient float32 memory
    and keep the number of kernel launches low.

    NaN values are not guaranteed to be preserved, depending on their bit pattern a NaN may be rounded to zero.
    Non-finite values are not guarded, callers should check for them where it matters.

    Parameters
    ----------
    tensors
        bfloat16 tensors to update in-place, all on a single device.
    targets
        Tensors to interpolate towards, matching tensors in shape (any floating point dtype), on the same device.
    weight
        Interpolation weight, the update is tensor + weight * (target - tensor).
    generator
        Random number generator for the rounding, if not set use the global RNG.
        The same seed reproduces the same rounding only on identical device types.
    chunk_numel
        Maximum number of elements processed together, larger tensors are split.
    """

    def _update_chunk(chunk_tensors: list[torch.Tensor], chunk_targets: list[torch.Tensor]) -> None:
        x = torch.concat([t.reshape(-1) for t in chunk_tensors]).float()
        x.lerp_(torch.concat([t.reshape(-1) for t in chunk_targets]).float(), weight)

        # bfloat16 is the upper 16 bits of float32: add random lower bits, then truncate them
        bits = x.view(torch.int32)
        bits.add_(torch.randint(0, 1 << 16, bits.size(), dtype=torch.int32, device=bits.device, generator=generator))
        bits.bitwise_and_(-(1 << 16))

        x_split = x.split([t.numel() for t in chunk_tensors])
        torch._foreach_copy_(chunk_tensors, [xs.view_as(t) for xs, t in zip(x_split, chunk_tensors)])

    def _split_by_numel(tensor: torch.Tensor) -> list[torch.Tensor]:
        # Split by shape only, so equal shapes split into matching views regardless of memory layout
        if tensor.numel() <= chunk_numel:
            return [tensor]

        row_numel = tensor.numel() // tensor.size(0)
        if row_numel <= chunk_numel:
            return list(tensor.split(chunk_numel // row_numel))

        return [view for row in tensor.unbind(0) for view in _split_by_numel(row)]

    chunk_tensors: list[torch.Tensor] = []
    chunk_targets: list[torch.Tensor] = []
    numel = 0
    for tensor, target in zip(tensors, targets, strict=True):
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"Expected bfloat16 tensors, got {tensor.dtype}")
        if tensor.size() != target.size():
            raise ValueError(f"Shape mismatch between tensor {tensor.size()} and target {target.size()}")

        for tensor_view, target_view in zip(_split_by_numel(tensor), _split_by_numel(target), strict=True):
            if numel > 0 and numel + tensor_view.numel() > chunk_numel:
                _update_chunk(chunk_tensors, chunk_targets)
                chunk_tensors = []
                chunk_targets = []
                numel = 0

            chunk_tensors.append(tensor_view)
            chunk_targets.append(target_view)
            numel += tensor_view.numel()

    if len(chunk_tensors) > 0:
        _update_chunk(chunk_tensors, chunk_targets)


@torch.no_grad()  # type: ignore[untyped-decorator]
def ema_update_(
    averaged: Sequence[torch.Tensor],
    current: Sequence[torch.Tensor],
    decay: float,
    stochastic_rounding: bool = False,
    generator: Optional[torch.Generator] = None,
) -> None:
    """
    In-place exponential moving average update, averaged = decay * averaged + (1 - decay) * current

    Floating point tensors are updated with a fused linear interpolation. When stochastic_rounding is set,
    bfloat16 tensors are updated with lerp_bf16_stochastic_rounding_ instead, so updates below bfloat16
    resolution are not lost. Other tensors (e.g. BatchNorm num_batches_tracked) are copied.
    A zero decay copies all tensors directly.

    Sharded tensors (DTensor, e.g. FSDP parameters) are updated through their local shards, so averaged and
    current must be sharded identically.

    Parameters
    ----------
    averaged
        Averaged tensors to update in-place.
    current
        Current tensors, matching averaged in shape, dtype and device.
    decay
        Decay of the moving average.
    stochastic_rounding
        Use stochastic rounding for bfloat16 tensors.
    generator
        Random number generator for the stochastic rounding, if not set use the global RNG.
    """

    sr_averaged: list[torch.Tensor] = []
    sr_current: list[torch.Tensor] = []
    lerp_averaged: list[torch.Tensor] = []
    lerp_current: list[torch.Tensor] = []
    copy_averaged: list[torch.Tensor] = []
    copy_current: list[torch.Tensor] = []
    for avg, cur in zip(averaged, current, strict=True):
        if isinstance(avg, DTensor) is True:
            # In-place writes to the local shard update the sharded tensor
            avg = avg.to_local()
            cur = cur.to_local()

        if avg.size() != cur.size():
            raise ValueError(f"Shape mismatch, got {avg.size()} and {cur.size()}")

        if decay == 0.0 or (avg.is_floating_point() is False and avg.is_complex() is False):
            # A plain copy, no interpolation or rounding needed
            copy_averaged.append(avg)
            copy_current.append(cur)
        elif stochastic_rounding is True and avg.dtype == torch.bfloat16:
            sr_averaged.append(avg)
            sr_current.append(cur)
        else:
            lerp_averaged.append(avg)
            lerp_current.append(cur)

    if len(sr_averaged) > 0:
        lerp_bf16_stochastic_rounding_(sr_averaged, sr_current, 1.0 - decay, generator=generator)
    if len(lerp_averaged) > 0:
        torch._foreach_lerp_(lerp_averaged, lerp_current, 1.0 - decay)
    if len(copy_averaged) > 0:
        torch._foreach_copy_(copy_averaged, copy_current)


class ExponentialMovingAverage(torch.optim.swa_utils.AveragedModel):
    """
    Maintains moving averages of model parameters using an exponential decay

    When stochastic_rounding is set, bfloat16 parameters and buffers are updated with stochastic rounding,
    see ema_update_. The rounding uses a private generator per device seeded with seed, so the global RNG
    is untouched and replicas with identical weights (e.g. DDP ranks) stay in sync.

    The averaged model must keep the dtype of the source model, mixed dtypes are not supported.

    See: "Averaging Weights Leads to Wider Optima and Better Generalization"
    https://arxiv.org/abs/1803.05407
    """

    def __init__(
        self,
        model: torch.nn.Module,
        decay: float,
        device: torch.device,
        stochastic_rounding: bool = False,
        seed: int = 0,
    ) -> None:
        generators: dict[torch.device, torch.Generator] = {}

        def ema_avg(
            averaged_params: Sequence[torch.Tensor], model_params: Sequence[torch.Tensor], _num_averaged: torch.Tensor
        ) -> None:
            generator = None
            if stochastic_rounding is True:
                param_device = averaged_params[0].device
                if param_device not in generators:
                    generators[param_device] = torch.Generator(device=param_device).manual_seed(seed)

                generator = generators[param_device]

            ema_update_(
                averaged_params, model_params, decay, stochastic_rounding=stochastic_rounding, generator=generator
            )

        super().__init__(model, device, multi_avg_fn=ema_avg, use_buffers=True)


def ema_model(args: argparse.Namespace, net: torch.nn.Module, device: torch.device) -> ExponentialMovingAverage:
    # Decay adjustment that aims to keep the decay independent of other hyper-parameters originally
    # proposed at: https://github.com/facebookresearch/pycls/blob/f8cd9627/pycls/core/net.py#L123
    #
    # total_ema_updates = (Dataset_size / n_GPUs) * epochs / (batch_size_per_gpu * grad_accum_steps * EMA_steps)
    # We consider constant = Dataset_size for a given dataset/setup and omit it. Thus:
    # adjust = 1 / total_ema_updates ~= n_GPUs * batch_size_per_gpu * grad_accum_steps * EMA_steps / epochs

    adjust = args.world_size * args.batch_size * args.grad_accum_steps * args.model_ema_steps / args.epochs
    alpha = 1.0 - args.model_ema_decay
    alpha = min(1.0, alpha * adjust)
    model_ema = ExponentialMovingAverage(
        net,
        device=device,
        decay=1.0 - alpha,
        stochastic_rounding=args.no_model_ema_stochastic_rounding is False,
        seed=(args.seed or 0) + (args.resume_epoch or 0),
    )

    return model_ema


###############################################################################
# Optimizer Parameter Groups
###############################################################################


def group_by_regex(strings: list[str], pattern: str) -> list[list[str]]:
    groups: list[list[str]] = []
    current_group: list[str] = []
    current_block: Optional[tuple[str, ...]] = None

    for s in strings:
        match = re.search(pattern, s)
        if match is not None:
            block_key = match.groups()
            if block_key != current_block:
                if len(current_group) > 0:
                    groups.append(current_group)

                current_group = []
                current_block = block_key

        elif current_block is not None:
            if len(current_group) > 0:
                groups.append(current_group)

            current_group = []
            current_block = None

        current_group.append(s)

    if len(current_group) > 0:
        groups.append(current_group)

    return groups


def freeze_modules_by_name(model: torch.nn.Module, module_names: Sequence[str]) -> None:
    """
    Freeze parameters under exact dotted module paths

    Module names are resolved against 'model.named_modules()'. All names are
    validated before any parameters are changed.
    """

    model = unwrap_compiled_module(model)
    modules_by_name = dict(model.named_modules())
    invalid_module_names = [name for name in module_names if len(name) == 0 or name not in modules_by_name]
    if len(invalid_module_names) > 0:
        formatted_names = ", ".join(repr(name) for name in invalid_module_names)
        raise ValueError(f"{model.__class__.__name__} does not define module(s): {formatted_names}")

    for module_name in module_names:
        modules_by_name[module_name].requires_grad_(False)


def freeze_layers_by_block_group_regex(model: torch.nn.Module, num_layers: int) -> int:
    """
    Freeze the first N regex-matched block groups defined by model.block_group_regex

    Passing 0 freezes the parameter groups that appear before the first
    regex-matched block group, without freezing that block group itself.

    Any parameter groups that appear before the last frozen regex-matched block
    (for example a stem, patch embedding, positional embedding, or stage transition
    group) are frozen as part of the frozen prefix, but do not count toward N.

    Models can keep specific parameters trainable by declaring their names in 'layer_freeze_exempt_parameters'.
    """

    model = unwrap_compiled_module(model)
    block_group_regex = getattr(model, "block_group_regex", None)
    if block_group_regex is None:
        raise ValueError(f"{model.__class__.__name__} does not define block_group_regex")

    groups = group_by_regex([name for name, _ in model.named_parameters()], block_group_regex)
    matched_groups = [group for group in groups if re.search(block_group_regex, group[0]) is not None]
    if len(matched_groups) == 0:
        raise ValueError(f"{model.__class__.__name__} block_group_regex did not match any parameters")

    if num_layers > len(matched_groups):
        logger.warning(
            f"Requested freezing {num_layers} layers, but only {len(matched_groups)} are available, freezing all layers"
        )
        num_layers = len(matched_groups)

    if num_layers == 0:
        first_matched_group_idx = next(idx for idx, group in enumerate(groups) if group in matched_groups)
        frozen_groups = groups[:first_matched_group_idx]
    else:
        frozen_groups = matched_groups[:num_layers]
        frozen_group_names = {group[0] for group in frozen_groups}
        last_frozen_group_idx = max(idx for idx, group in enumerate(groups) if group[0] in frozen_group_names)
        frozen_groups = groups[: last_frozen_group_idx + 1]

    frozen_parameter_names = {name for group in frozen_groups for name in group}
    exempt_parameter_names: frozenset[str] = getattr(model, "layer_freeze_exempt_parameters", frozenset())
    for name, parameter in model.named_parameters():
        if name in frozen_parameter_names and name not in exempt_parameter_names:
            parameter.requires_grad_(False)

    return num_layers


def unwrap_compiled_module(module: torch.nn.Module) -> torch.nn.Module:
    """
    Unwrap a torch.compile wrapper and return the original module
    """

    orig_mod = getattr(module, "_orig_mod", None)
    if isinstance(orig_mod, torch.nn.Module):
        return orig_mod

    return module


def count_layers(model: torch.nn.Module) -> int:
    num_layers = 0
    module_stack = [unwrap_compiled_module(model)]
    visited_modules: list[int] = []
    while len(module_stack) > 0:
        skip_module = False
        module = module_stack.pop()
        if id(module) in visited_modules:
            skip_module = True

        visited_modules.append(id(module))
        parameters_found = False
        for _, _ in module.named_parameters(recurse=False):
            if skip_module is True:
                break

            parameters_found = True

        if parameters_found is True:
            num_layers += 1

        for _, child_module in reversed(list(module.named_children())):
            module_stack.append(child_module)

    return num_layers


def optimizer_parameter_groups(
    model: torch.nn.Module,
    weight_decay: float,
    base_lr: float,
    norm_weight_decay: Optional[float] = None,
    custom_keys_weight_decay: Optional[list[tuple[str, float]]] = None,
    custom_layer_weight_decay: Optional[dict[str, float]] = None,
    layer_decay: Optional[float] = None,
    backbone_layer_decay: Optional[float] = None,
    layer_decay_min_scale: Optional[float] = None,
    layer_decay_no_opt_scale: Optional[float] = None,
    bias_lr: Optional[float] = None,
    backbone_lr: Optional[float] = None,
    backbone_prefix: str = "backbone",
    custom_layer_lr_scale: Optional[dict[str, float]] = None,
) -> list[dict[str, Any]]:
    """
    Return parameter groups for optimizers with per-parameter weight decay

    This function creates parameter groups with customizable weight decay, layer-wise
    learning rate scaling and special handling for different parameter types. It supports
    advanced optimization techniques like layer decay and custom weight decay rules.

    Referenced from https://github.com/pytorch/vision/blob/main/references/classification/utils.py and from
    https://github.com/karpathy/minGPT/blob/3ed14b2cec0dfdad3f4b2831f2b4a86d11aef150/mingpt/model.py#L136

    Layer decay optimization trick from: https://github.com/huggingface/pytorch-image-models/pull/2537/files

    Parameters
    ----------
    model
        The PyTorch model whose parameters will be grouped for optimization.
    weight_decay
        Default weight decay (L2 regularization) value applied to parameters.
    base_lr
        Base learning rate that will be scaled by lr_scale factors for each parameter group.
    norm_weight_decay
        Weight decay value specifically for normalization layers. If None, uses weight_decay.
    custom_keys_weight_decay
        List of (parameter_name, weight_decay) tuples for applying custom weight decay
        values to specific parameters by name matching.
    custom_layer_weight_decay
        Dictionary mapping layer name substrings to custom weight decay values.
        Applied to parameters whose names contain the specified keys.
    layer_decay
        Layer-wise learning rate decay factor.
    backbone_layer_decay
        Layer-wise learning rate decay factor for backbone parameters only.
    layer_decay_min_scale
        Minimum learning rate scale factor when using layer decay. Prevents layers from having too small learning rates.
    layer_decay_no_opt_scale
        Learning rate scale threshold below which parameters are frozen (requires_grad=False).
    bias_lr
        Custom learning rate for bias parameters (parameters ending with '.bias').
    backbone_lr
        Custom learning rate for backbone parameters (parameters starting with the configured backbone_prefix).
    backbone_prefix
        Dotted module path used to identify the backbone subtree for backbone-specific LR rules.
    custom_layer_lr_scale
        Dictionary mapping layer name substrings to custom lr_scale values.
        Applied to parameters whose names contain the specified keys.

    Returns
    -------
    Parameter group dictionaries suitable for PyTorch optimizers.

    Notes
    -----
    - The function handles duplicate parameters (module aliases) by warning and skipping them
    - Layer grouping is determined by the model's 'block_group_regex' attribute if available,
      otherwise layers are counted sequentially
    - Parameters with requires_grad=False are automatically skipped
    - Custom key matching supports both full parameter names and shortened names for nested modules
    """

    model = unwrap_compiled_module(model)

    norm_classes = (
        torch.nn.modules.batchnorm._BatchNorm,
        torch.nn.LayerNorm,
        torch.nn.GroupNorm,
        torch.nn.RMSNorm,
        torch.nn.modules.instancenorm._InstanceNorm,
        torch.nn.LocalResponseNorm,
        NormBase,
    )

    block_group_regex = getattr(model, "block_group_regex", None)
    if block_group_regex is not None:
        names = [n for n, _ in model.named_parameters()]
        groups = group_by_regex(names, block_group_regex)
        group_map = {item: index for index, sublist in enumerate(groups) for item in sublist}
        num_layers = len(groups)
    else:
        group_map = {}
        num_layers = count_layers(model)
        if layer_decay is not None:
            logger.warning("Assigning lr scaling (layer decay) without a block group map")

    backbone_group_map: dict[str, int] = {}
    backbone_num_layers = 0
    if backbone_layer_decay is not None:
        backbone_module = unwrap_compiled_module(model.get_submodule(backbone_prefix))
        backbone_block_group_regex = getattr(backbone_module, "block_group_regex", None)
        if backbone_block_group_regex is not None:
            names = [n for n, _ in backbone_module.named_parameters()]
            groups = group_by_regex(names, backbone_block_group_regex)
            backbone_group_map = {
                f"{backbone_prefix}.{item}": index for index, sublist in enumerate(groups) for item in sublist
            }
            backbone_num_layers = len(groups)
        else:
            backbone_group_map = {}
            backbone_num_layers = count_layers(backbone_module)
            logger.warning("Assigning lr scaling (backbone layer decay) without a block group map")

    # Build layer scale
    if layer_decay_min_scale is None:
        layer_decay_min_scale = 0.0

    layer_scales = []
    if layer_decay is not None:
        layer_max = num_layers - 1
        layer_scales = [max(layer_decay_min_scale, layer_decay ** (layer_max - i)) for i in range(num_layers)]
        logger.info(f"Layer scaling ranges from {min(layer_scales)} to {max(layer_scales)} across {num_layers} layers")

    backbone_layer_scales = []
    if backbone_layer_decay is not None:
        backbone_layer_max = backbone_num_layers - 1
        backbone_layer_scales = [
            max(layer_decay_min_scale, backbone_layer_decay ** (backbone_layer_max - i))
            for i in range(backbone_num_layers)
        ]
        logger.info(
            "Backbone layer scaling ranges from "
            f"{min(backbone_layer_scales)} to {max(backbone_layer_scales)} across {backbone_num_layers} layers "
            f"for {backbone_prefix}"
        )

    # Set weight decay and layer decay
    idx = 0
    backbone_idx = 0
    params = []
    module_stack_with_prefix = [(model, "")]
    visited_modules = []
    while len(module_stack_with_prefix) > 0:  # pylint: disable=too-many-nested-blocks
        skip_module = False
        module, prefix = module_stack_with_prefix.pop()
        is_backbone_module = prefix == backbone_prefix or prefix.startswith(f"{backbone_prefix}.")
        if id(module) in visited_modules:
            skip_module = True

        visited_modules.append(id(module))
        parameters_found = False
        for name, p in module.named_parameters(recurse=False):
            target_name = f"{prefix}.{name}" if prefix != "" else name
            idx = group_map.get(target_name, idx)
            is_backbone_param = target_name.startswith(f"{backbone_prefix}.")
            if backbone_layer_decay is not None and is_backbone_param is True:
                backbone_idx = backbone_group_map.get(target_name, backbone_idx)
            if skip_module is True:
                break

            parameters_found = True
            if p.requires_grad is False:
                continue
            if layer_decay_no_opt_scale is not None:
                if backbone_layer_decay is not None and is_backbone_param is True:
                    if backbone_layer_scales and backbone_layer_scales[backbone_idx] < layer_decay_no_opt_scale:
                        p.requires_grad_(False)
                elif layer_decay is not None:
                    if layer_scales[idx] < layer_decay_no_opt_scale:
                        p.requires_grad_(False)

            is_custom_key = False
            if custom_keys_weight_decay is not None:
                for key, custom_wd in custom_keys_weight_decay:
                    target_name_for_custom_key = f"{prefix}.{name}" if prefix != "" and "." in key else name
                    if key == target_name_for_custom_key:
                        # Calculate lr_scale (from layer_decay/backbone_layer_decay or custom_layer_lr_scale)
                        if layer_decay is not None and (backbone_layer_decay is None or is_backbone_param is False):
                            lr_scale = layer_scales[idx]
                        elif backbone_layer_decay is not None and is_backbone_param is True:
                            lr_scale = backbone_layer_scales[backbone_idx]
                        else:
                            lr_scale = 1.0
                        if custom_layer_lr_scale is not None:
                            for layer_name_key, custom_scale in custom_layer_lr_scale.items():
                                if layer_name_key in target_name:
                                    lr_scale = custom_scale
                                    break

                        # Apply custom layer weight decay (substring matching)
                        wd = custom_wd
                        if custom_layer_weight_decay is not None:
                            for layer_name_key, custom_wd_value in custom_layer_weight_decay.items():
                                if layer_name_key in target_name:
                                    wd = custom_wd_value
                                    break

                        d = {
                            "params": p,
                            "weight_decay": wd,
                            "wd_scheduled": False,  # Explicit weight decay, kept fixed by weight decay schedules
                            "lr_scale": lr_scale,  # Used only for reference/debugging
                        }

                        # Apply learning rate based on priority: bias_lr > backbone_lr > lr_scale
                        if bias_lr is not None and target_name.endswith(".bias") is True:
                            d["lr"] = bias_lr
                        elif backbone_lr is not None and is_backbone_param is True:
                            d["lr"] = backbone_lr * lr_scale if backbone_layer_decay is not None else backbone_lr
                        elif lr_scale != 1.0:
                            d["lr"] = base_lr * lr_scale

                        params.append(d)
                        is_custom_key = True
                        break

            if is_custom_key is False:
                if norm_weight_decay is not None and isinstance(module, norm_classes):
                    wd = norm_weight_decay
                    wd_scheduled = False
                else:
                    wd = weight_decay
                    wd_scheduled = True

                # Apply custom layer weight decay (substring matching)
                if custom_layer_weight_decay is not None:
                    for layer_name_key, custom_wd_value in custom_layer_weight_decay.items():
                        if layer_name_key in target_name:
                            wd = custom_wd_value
                            wd_scheduled = False
                            break

                # Calculate lr_scale (from layer_decay/backbone_layer_decay or custom_layer_lr_scale)
                if layer_decay is not None and (backbone_layer_decay is None or is_backbone_param is False):
                    lr_scale = layer_scales[idx]
                elif backbone_layer_decay is not None and is_backbone_param is True:
                    lr_scale = backbone_layer_scales[backbone_idx]
                else:
                    lr_scale = 1.0
                if custom_layer_lr_scale is not None:
                    for layer_name_key, custom_scale in custom_layer_lr_scale.items():
                        if layer_name_key in target_name:
                            lr_scale = custom_scale
                            break

                d = {
                    "params": p,
                    "weight_decay": wd,
                    "wd_scheduled": wd_scheduled,  # Base weight decay, follows weight decay schedules
                    "lr_scale": lr_scale,  # Used only for reference/debugging
                }

                # Apply learning rate based on priority: bias_lr > backbone_lr > lr_scale
                if bias_lr is not None and target_name.endswith(".bias") is True:
                    d["lr"] = bias_lr
                elif backbone_lr is not None and is_backbone_param is True:
                    d["lr"] = backbone_lr * lr_scale if backbone_layer_decay is not None else backbone_lr
                elif lr_scale != 1.0:
                    d["lr"] = base_lr * lr_scale

                params.append(d)

        if parameters_found is True:
            idx += 1
            if is_backbone_module is True:
                backbone_idx += 1

        for child_name, child_module in reversed(list(module.named_children())):
            child_prefix = f"{prefix}.{child_name}" if prefix != "" else child_name
            module_stack_with_prefix.append((child_module, child_prefix))

    # Coalesce parameters with identical optimizer settings. Keeping the first occurrence
    # of each settings tuple makes group order stable, while appending preserves parameter
    # order within each group.
    merged_params: dict[tuple[Optional[float], float, bool, float], dict[str, Any]] = {}
    for param_group in params:
        group_key = (
            param_group.get("lr"),
            param_group["weight_decay"],
            param_group["wd_scheduled"],
            param_group["lr_scale"],
        )
        if group_key not in merged_params:
            merged_params[group_key] = {**param_group, "params": []}

        merged_params[group_key]["params"].append(param_group["params"])

    return list(merged_params.values())


def get_wd_custom_keys(args: argparse.Namespace) -> list[tuple[str, float]]:
    custom_keys_weight_decay = []
    if args.bias_weight_decay is not None:
        custom_keys_weight_decay.append(("bias", args.bias_weight_decay))

    if args.transformer_embedding_decay is not None:
        for key in [
            "cls_token",
            "class_token",
            "reg_tokens",
            "mask_token",
            "pos_embed",
            "pos_embedding",
            "pos_embed_win",
            "position_embedding",
            "relative_position_bias_table",
            "rel_pos_h",
            "rel_pos_w",
            "decoder_embed",
        ]:
            custom_keys_weight_decay.append((key, args.transformer_embedding_decay))

    return custom_keys_weight_decay


###############################################################################
# Components Setup
###############################################################################


def reset_optimizer_states(
    optimizer: torch.optim.Optimizer, model: torch.nn.Module, param_names: Sequence[str]
) -> None:
    """
    Drop the optimizer states (e.g., Adam moments) of the given parameters, so they restart from fresh states

    Used after loading an optimizer state for parameters replaced by a resize (see fs_ops.adjust_size_and_get_replaced).
    Their parameter group, and so their learning rate and weight decay, is unchanged.
    Parameter names are relative to the given model.
    """

    if len(param_names) == 0:
        return

    params = dict(unwrap_compiled_module(model).named_parameters())
    for name in param_names:
        optimizer.state.pop(params[name], None)

    logger.info(f"Reset optimizer states of resized parameters: {', '.join(param_names)}")


def apply_wd_schedule(optimizer: torch.optim.Optimizer, wd: float) -> None:
    """
    Set the scheduled weight decay on the parameter groups that follow the schedule

    Only groups built from the base weight decay (marked "wd_scheduled" by optimizer_parameter_groups)
    are updated. Groups with a custom weight decay (e.g., norm layers, biases or named layers)
    keep their fixed value.
    """

    for param_group in optimizer.param_groups:
        if param_group["wd_scheduled"] is True:
            param_group["weight_decay"] = wd


def get_optimizer(parameters: list[dict[str, Any]], l_rate: float, args: argparse.Namespace) -> torch.optim.Optimizer:
    opt: OptimizerType = args.opt
    kwargs = {}
    if getattr(args, "opt_eps", None) is not None:
        kwargs["eps"] = args.opt_eps
    if getattr(args, "opt_betas", None) is not None:
        kwargs["betas"] = args.opt_betas
    if getattr(args, "opt_alpha", None) is not None:
        kwargs["alpha"] = args.opt_alpha
    if getattr(args, "opt_fused", False) is True:
        kwargs["fused"] = True

    # For optimizer compilation
    # lr = torch.tensor(l_rate) - Causes weird LR scheduling bugs
    lr = l_rate
    if getattr(args, "compile_opt", False) is True:
        if opt not in ("sgd", "lamb", "lambw", "lars"):
            logger.debug("Setting optimizer capturable to True")
            kwargs["capturable"] = True

    if opt == "sgd":
        optimizer = torch.optim.SGD(
            parameters, lr=lr, momentum=args.momentum, nesterov=args.nesterov, weight_decay=args.wd
        )
    elif opt == "rmsprop":
        if "alpha" not in kwargs:
            kwargs["alpha"] = 0.9
        if "eps" not in kwargs:
            kwargs["eps"] = 0.0316

        optimizer = torch.optim.RMSprop(parameters, lr=lr, momentum=args.momentum, weight_decay=args.wd, **kwargs)
    elif opt == "adam":
        optimizer = torch.optim.Adam(parameters, lr=lr, weight_decay=args.wd, **kwargs)
    elif opt == "adamw":
        optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=args.wd, **kwargs)
    elif opt == "nadam":
        optimizer = torch.optim.NAdam(parameters, lr=lr, weight_decay=args.wd, **kwargs)
    elif opt == "nadamw":
        optimizer = torch.optim.NAdam(parameters, lr=lr, weight_decay=args.wd, decoupled_weight_decay=True, **kwargs)
    elif opt == "lamb":
        optimizer = Lamb(parameters, lr=lr, weight_decay=args.wd, **kwargs)
    elif opt == "lambw":
        optimizer = Lamb(parameters, lr=lr, weight_decay=args.wd, decoupled_decay=True, **kwargs)
    elif opt == "lars":
        optimizer = Lars(
            parameters, lr=lr, momentum=args.momentum, nesterov=args.nesterov, weight_decay=args.wd, **kwargs
        )
    else:
        raise ValueError("Unknown optimizer")

    logger.debug(f"Created {opt} optimizer with lr={lr}, weight_decay={args.wd}")

    return optimizer


def get_scheduler(
    optimizer: torch.optim.Optimizer, steps_per_epoch: int, args: argparse.Namespace
) -> torch.optim.lr_scheduler.LRScheduler:
    # At first, we translate everything into "steps"
    begin_step = 0
    if args.resume_epoch is not None:
        begin_step = args.resume_epoch * steps_per_epoch

    steps = args.epochs * steps_per_epoch

    if args.warmup_epochs is not None:
        warmup_steps = args.warmup_epochs * steps_per_epoch
    elif args.warmup_steps is not None:
        warmup_steps = args.warmup_steps
    else:
        warmup_steps = 0

    if args.cooldown_epochs is not None:
        cooldown_steps = args.cooldown_epochs * steps_per_epoch
    elif args.cooldown_steps is not None:
        cooldown_steps = args.cooldown_steps
    else:
        cooldown_steps = 0

    # Warmup steps is given in absolute number from 0
    remaining_warmup = max(0, warmup_steps - begin_step)

    # Absolute step at which the freshly constructed main scheduler begins
    main_start_step = begin_step + remaining_warmup

    # Cooldown steps is given in absolute number from the end
    remaining_cooldown = min(cooldown_steps, steps - begin_step)

    main_steps = steps - begin_step - remaining_warmup - remaining_cooldown - 1
    logger.debug(f"Scheduler using {steps_per_epoch} steps per epoch")

    logger.debug(
        f"Scheduler {args.lr_scheduler} set for {steps} steps of which {warmup_steps} "
        f"are warmup and {cooldown_steps} are cooldown"
    )
    logger.debug(
        f"Currently starting from step {begin_step} with {remaining_warmup} remaining warmup steps "
        f"and {remaining_cooldown} remaining cooldown steps"
    )
    logger.debug(f"Main scheduler has {main_steps} steps")

    # A single remaining main step gives main_steps == 0, but a decay schedule cannot span zero steps
    decay_steps = 1 if main_steps == 0 else main_steps

    if args.lr_scheduler == "constant":
        main_scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=1)
    elif args.lr_scheduler == "step":
        # StepLR step_size is relative to when the freshly constructed main scheduler starts:
        # after warmup for a new run, or at begin_step for a weight-only resume after warmup
        main_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=args.lr_step_size, gamma=args.lr_step_gamma
        )
    elif args.lr_scheduler == "multistep":
        # MultiStepLR milestones are local to the main scheduler, while args.lr_steps
        # contains absolute training steps
        adjusted_milestones = [
            milestone - main_start_step for milestone in args.lr_steps if milestone >= main_start_step
        ]
        if len(adjusted_milestones) == 0:
            logger.debug(
                f"No MultiStepLR milestones remain at or after absolute step {main_start_step}. "
                "Using an empty milestone list."
            )
            adjusted_milestones = []

        logger.debug(
            f"MultiStepLR milestones adjusted from {args.lr_steps} to {adjusted_milestones} "
            f"(main scheduler starts at absolute step {main_start_step})"
        )
        main_scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=adjusted_milestones, gamma=args.lr_step_gamma
        )
    elif args.lr_scheduler == "cosine":
        cosine_fraction = args.lr_cosine_fraction
        cosine_t_max = round(decay_steps / cosine_fraction)
        if cosine_fraction != 1.0:
            logger.debug(
                f"Adjusted cosine T_max from {decay_steps} to {cosine_t_max} using cosine_fraction={cosine_fraction}"
            )

        has_layer_decay = (
            getattr(args, "layer_decay", None) is not None or getattr(args, "backbone_layer_decay", None) is not None
        )
        if args.lr_cosine_min != 0.0 and has_layer_decay:
            logger.warning(
                f"Cosine eta_min={args.lr_cosine_min} is an absolute minimum shared by all optimizer parameter "
                "groups, so it will not preserve layer-decay learning-rate ratios. Consider using "
                "--lr-cosine-min 0, or --layer-decay-no-opt-scale to freeze layers below a chosen learning-rate "
                "scale."
            )

        main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cosine_t_max, eta_min=args.lr_cosine_min
        )
    elif args.lr_scheduler == "polynomial":
        main_scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=decay_steps, power=args.lr_power)
    elif args.lr_scheduler == "reciprocal-sqrt":
        main_scheduler = ReciprocalSquareRootLR(optimizer)
    else:
        raise ValueError("Unknown learning rate scheduler")

    # Handle warmup and cooldown
    if warmup_steps > 0 or cooldown_steps > 0:
        schedulers = []
        milestones = []
        if warmup_steps > 0:
            warmup_lr_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=args.lr_warmup_decay if remaining_warmup > 0 else 1.0,
                total_iters=remaining_warmup,
            )
            schedulers.append(warmup_lr_scheduler)
            milestones.append(remaining_warmup)

        schedulers.append(main_scheduler)

        if cooldown_steps > 0:
            cooldown_lr_scheduler = CooldownLR(optimizer, total_steps=remaining_cooldown)
            schedulers.append(cooldown_lr_scheduler)
            milestones.append(remaining_warmup + main_steps + 1)

        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=schedulers, milestones=milestones)

    else:
        scheduler = main_scheduler

    return scheduler


def get_amp_scaler(
    device: torch.device, amp: bool, amp_dtype_str: str
) -> tuple[Optional[torch.amp.GradScaler], Optional[torch.dtype]]:
    if amp is True:
        scaler = torch.amp.GradScaler(device.type)
        amp_dtype = getattr(torch, amp_dtype_str)
    else:
        scaler = None
        amp_dtype = None

    return (scaler, amp_dtype)


@overload
def get_samplers(
    args: argparse.Namespace,
    training_dataset: torch.utils.data.Dataset,
    validation_dataset: None,
    device: torch.device,
    infinite: bool = False,
) -> tuple[torch.utils.data.Sampler, None]: ...


@overload
def get_samplers(
    args: argparse.Namespace,
    training_dataset: torch.utils.data.Dataset,
    validation_dataset: torch.utils.data.Dataset,
    device: torch.device,
    infinite: bool = False,
) -> tuple[torch.utils.data.Sampler, torch.utils.data.Sampler]: ...


def get_samplers(
    args: argparse.Namespace,
    training_dataset: torch.utils.data.Dataset,
    validation_dataset: Optional[torch.utils.data.Dataset],
    device: torch.device,
    infinite: bool = False,
) -> tuple[torch.utils.data.Sampler, Optional[torch.utils.data.Sampler]]:
    if args.seed is None:
        seed = int(torch.empty((), dtype=torch.int64).random_().item())
        if is_dist_available_and_initialized() is True:
            seed_tensor = torch.tensor(seed, dtype=torch.int64, device=device)
            dist.broadcast(seed_tensor, src=0, async_op=False)
            seed = int(seed_tensor.item())
    else:
        seed = args.seed

    ra_sampler = getattr(args, "ra_sampler", False)
    if args.distributed is True:
        if infinite is True:
            if ra_sampler is True:
                train_sampler = InfiniteRASampler(
                    training_dataset,
                    num_replicas=args.world_size,
                    rank=args.rank,
                    shuffle=True,
                    seed=seed,
                    repetitions=args.ra_reps,
                )
            else:
                train_sampler = InfiniteDistributedSampler(
                    training_dataset, num_replicas=args.world_size, rank=args.rank, shuffle=True, seed=seed
                )
        else:
            if ra_sampler is True:
                train_sampler = RASampler(
                    training_dataset,
                    num_replicas=args.world_size,
                    rank=args.rank,
                    shuffle=True,
                    seed=seed,
                    repetitions=args.ra_reps,
                )
            else:
                train_sampler = torch.utils.data.distributed.DistributedSampler(
                    training_dataset, shuffle=True, seed=seed
                )

        if validation_dataset is None:
            validation_sampler = None
        else:
            validation_sampler = torch.utils.data.distributed.DistributedSampler(validation_dataset, shuffle=False)

    else:
        if ra_sampler is True:
            raise ValueError("Repeated Augmentation (--ra-sampler) requires distributed training")

        if infinite is True:
            train_sampler = InfiniteSampler(training_dataset, shuffle=True, seed=seed)
        else:
            # A single replica shuffles the whole dataset without padding, and the order of each epoch
            # derives from seed + epoch (set_epoch), so resumed runs continue the epoch sequence
            train_sampler = torch.utils.data.distributed.DistributedSampler(
                training_dataset, num_replicas=1, rank=0, shuffle=True, seed=seed
            )

        if validation_dataset is None:
            validation_sampler = None
        else:
            validation_sampler = torch.utils.data.SequentialSampler(validation_dataset)

    return (train_sampler, validation_sampler)


def get_training_transform(args: argparse.Namespace) -> Callable[..., torch.Tensor]:
    return training_preset(
        args.size,
        args.aug_type,
        args.aug_level,
        get_rgb_stats(args.rgb_mode, args.rgb_mean, args.rgb_std),
        resize_min_scale=args.resize_min_scale,
        simple_crop=args.simple_crop,
        re_prob=args.re_prob,
        use_grayscale=args.use_grayscale,
        ra_num_ops=args.ra_num_ops,
        ra_magnitude=args.ra_magnitude,
        augmix_severity=args.augmix_severity,
        clip_color_jitter_prob=args.clip_color_jitter_prob,
        clip_gray_prob=args.clip_gray_prob,
        timm_magnitude=args.timm_magnitude,
        timm_num_ops=args.timm_num_ops,
        timm_magnitude_std=args.timm_magnitude_std,
    )


def get_naflex_training_transform(args: argparse.Namespace, spec: NaFlexBatchSpec) -> Callable[..., torch.Tensor]:
    return naflex_training_preset(
        spec.patch_size,
        spec.max_seq_len,
        args.aug_type,
        args.aug_level,
        get_rgb_stats(args.rgb_mode, args.rgb_mean, args.rgb_std),
        resize_min_scale=args.resize_min_scale,
        re_prob=args.re_prob,
        use_grayscale=args.use_grayscale,
        ra_num_ops=args.ra_num_ops,
        ra_magnitude=args.ra_magnitude,
        augmix_severity=args.augmix_severity,
        clip_color_jitter_prob=args.clip_color_jitter_prob,
        clip_gray_prob=args.clip_gray_prob,
        timm_magnitude=args.timm_magnitude,
        timm_num_ops=args.timm_num_ops,
        timm_magnitude_std=args.timm_magnitude_std,
    )


###############################################################################
# Metrics Tracking and Reporting
###############################################################################


def to_tensor(x: torch.Tensor | float, device: Optional[torch.device] = None) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device) if device is not None else x

    return torch.tensor(x, device=device)


class SmoothedValue:
    # Adapted from: https://github.com/facebookresearch/capi/blob/main/utils.py

    def __init__(self, window_size: int = 32) -> None:
        self.window_size = window_size
        self.deque: deque[torch.Tensor | float] = deque(maxlen=window_size)
        self.total: torch.Tensor | float = 0.0
        self.count: float = 0.0

    def clear(self) -> None:
        self.deque.clear()
        self.total = 0.0
        self.count = 0

    def update(self, value: torch.Tensor | float, n: int = 1) -> None:
        if isinstance(value, torch.Tensor):
            value = value.reshape(())  # Single-element tensors may come shaped [1]

        self.deque.append(value)
        self.count += n
        if isinstance(value, torch.Tensor):
            value = value.float()  # Low precision sums stop growing once the total is large

        self.total += value * n

    def _deque_to_tensor(
        self, dtype: Optional[torch.dtype] = None, device: Optional[torch.device] = None
    ) -> torch.Tensor:
        values = list(self.deque)
        tensors = [v for v in values if isinstance(v, torch.Tensor)]
        if len(tensors) > 0 and len(tensors) == len(values) and len({t.device for t in tensors}) == 1:
            # Stack on the values device, torch.tensor() would read back each tensor with a device sync
            return torch.stack(tensors).to(device=device, dtype=dtype)

        return torch.tensor(values, dtype=dtype, device=device)

    def synchronize_between_processes(self, device: torch.device, op: dist.ReduceOp = dist.ReduceOp.AVG) -> None:
        if is_dist_available_and_initialized() is False:
            return

        count = to_tensor(self.count).to(device=device, dtype=torch.float64).reshape(1)
        total = to_tensor(self.total).to(device=device, dtype=torch.float64).reshape(1)
        tensor_deque = self._deque_to_tensor(dtype=torch.float64, device=device)
        t = torch.concat([count, total, tensor_deque], dim=0)
        dist.all_reduce(t, op=op)
        self.count = t[0].cpu().item()  # The average can be fractional when ranks have different counts
        self.total = t[1]
        self.deque = deque(list(t[2:]), maxlen=self.window_size)

    @property
    def median(self) -> float:
        d = self._deque_to_tensor()
        return d.median().cpu().item()  # type: ignore[no-any-return]

    @property
    def avg(self) -> float:
        d = self._deque_to_tensor(dtype=torch.float32)
        return d.mean().cpu().item()  # type: ignore[no-any-return]

    @property
    def global_avg(self) -> float:
        return to_tensor(self.total, torch.device("cpu")).item() / self.count  # type: ignore[no-any-return]

    @property
    def max(self) -> float:
        return self._deque_to_tensor().max().cpu().item()  # type: ignore[no-any-return]

    @property
    def value(self) -> float:
        v = self.deque[-1]
        return to_tensor(v, torch.device("cpu")).item()  # type: ignore[no-any-return]


@torch.no_grad()  # type: ignore[untyped-decorator]
def accuracy(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    if y_pred.dim() > 1 and y_pred.size(1) > 1:
        y_pred = y_pred.argmax(dim=1)

    y_true = y_true.flatten()
    y_pred = y_pred.flatten()

    return (y_true == y_pred).sum() / y_true.numel()


@torch.no_grad()  # type: ignore[untyped-decorator]
def topk_accuracy(y_true: torch.Tensor, y_pred: torch.Tensor, topk: Sequence[int]) -> list[torch.Tensor]:
    maxk = min(max(topk), y_pred.size(1))
    batch_size = y_true.size(0)

    _, pred = y_pred.topk(maxk, dim=1, largest=True, sorted=True)
    correct = pred.eq(y_true.unsqueeze(1))

    res: list[torch.Tensor] = []
    for k in topk:
        k = min(k, maxk)
        correct_k = correct[:, :k].any(dim=1).sum(dtype=torch.float32)
        res.append((correct_k / batch_size))

    return res


###############################################################################
# CPU Resource Utilities
###############################################################################


def get_available_cpu_count() -> int:
    if hasattr(os, "sched_getaffinity") is True:
        return len(os.sched_getaffinity(0))

    cpu_count_fn = getattr(os, "process_cpu_count", os.cpu_count)  # process_cpu_count is Python 3.13+
    return cpu_count_fn() or 1


def _parse_slurm_tasks_per_node(value: str) -> int:
    """
    Return the largest task count from Slurm's compressed tasks per node format, e.g. "2(x3),1" -> 2
    """

    return max(int(item.split("(")[0]) for item in value.split(","))


def get_cpu_budget(available_cpus: int, distributed: bool, env: Optional[Mapping[str, str]] = None) -> int:
    """
    Estimate the number of CPUs available to a single training process

    Processes on the same node are assumed to share the available CPUs.
    For Slurm launches, an explicit per-task CPU allocation takes precedence over the task count.
    The Slurm step allocation limits the available CPUs even when CPU affinity is not enforced.
    CPU quotas (e.g. docker --cpus) are not considered, as they do not restrict CPU affinity.

    torchrun is identified by RANK, WORLD_SIZE and LOCAL_WORLD_SIZE. Without LOCAL_WORLD_SIZE,
    fall back to Slurm or Open MPI. If the local process count is unknown, assume one process per node.
    """

    if env is None:
        env = os.environ

    if "SLURM_CPUS_ON_NODE" in env:
        available_cpus = min(available_cpus, int(env["SLURM_CPUS_ON_NODE"]))

    num_local_processes: Optional[int] = None
    if "RANK" in env and "WORLD_SIZE" in env and "LOCAL_WORLD_SIZE" in env:
        # torch.distributed.run, torchrun
        launcher = "torchrun"
        num_local_processes = int(env["LOCAL_WORLD_SIZE"])
    elif "SLURM_PROCID" in env:
        # Slurm
        if "SLURM_CPUS_PER_TASK" in env:
            cpus_per_task = int(env["SLURM_CPUS_PER_TASK"])
            logger.debug(f"CPU budget: Slurm allocation of {cpus_per_task} CPUs per task")
            return max(1, min(available_cpus, cpus_per_task))

        launcher = "Slurm"
        if "SLURM_STEP_TASKS_PER_NODE" in env:
            num_local_processes = _parse_slurm_tasks_per_node(env["SLURM_STEP_TASKS_PER_NODE"])
        elif "SLURM_TASKS_PER_NODE" in env:
            num_local_processes = _parse_slurm_tasks_per_node(env["SLURM_TASKS_PER_NODE"])
    elif "OMPI_COMM_WORLD_RANK" in env:
        # Open MPI
        launcher = "Open MPI"
        if "OMPI_COMM_WORLD_LOCAL_SIZE" in env:
            num_local_processes = int(env["OMPI_COMM_WORLD_LOCAL_SIZE"])
    elif distributed is True:
        # Other, by CLI or exported rank variables
        launcher = "unknown launcher"
    else:
        launcher = "single-process"
        num_local_processes = 1

    if num_local_processes is None:
        logger.warning(
            f"Local process count not available ({launcher}), assuming a single process per node for the CPU budget"
        )
        num_local_processes = 1

    logger.debug(f"CPU budget: {launcher}, {available_cpus} CPUs shared by {num_local_processes} local processes")

    return max(1, available_cpus // num_local_processes)


def get_auto_num_workers(host_cpus: int, cpu_budget: int) -> int:
    baseline = min(12, max(host_cpus // 4, 4))

    # Reserve one CPU for the training process itself
    return max(1, min(baseline, cpu_budget - 1))


###############################################################################
# Distributed Training Utilities
###############################################################################


def _maybe_set_device(args: argparse.Namespace, device: torch.device) -> None:
    if device.type != "cuda" or torch.cuda.is_available() is False:
        return

    torch.cuda.set_device(args.local_rank)


def get_ddp_device_ids(device: torch.device, device_id: int) -> Optional[list[int]]:
    if device.type == "cuda":
        return [device_id]

    return None


def register_ddp_comm_hook(
    model: torch.nn.parallel.DistributedDataParallel, comm_dtype: Optional[DDPCommDType]
) -> None:
    if comm_dtype is None:
        return

    if comm_dtype == "float16":
        model.register_comm_hook(state=None, hook=default_hooks.fp16_compress_hook)
    elif comm_dtype == "bfloat16":
        model.register_comm_hook(state=None, hook=default_hooks.bf16_compress_hook)
    else:
        raise ValueError(f"Unsupported DDP communication dtype: {comm_dtype}")

    logger.info(f"Compressing DDP gradient communication to {comm_dtype}")


def init_distributed_mode(args: argparse.Namespace, device: torch.device) -> None:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        # torch.distributed.run, torchrun
        logger.debug("Detected PyTorch distributed environment (torchrun / torch.distributed.launch)")
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        args.local_rank = int(os.environ["LOCAL_RANK"])
    elif "SLURM_PROCID" in os.environ:
        # Slurm
        logger.debug("Detected Slurm distributed environment")
        args.rank = int(os.environ["SLURM_PROCID"])
        args.world_size = int(os.environ["SLURM_NTASKS"])
        args.local_rank = int(os.environ["SLURM_LOCALID"])
    elif "OMPI_COMM_WORLD_RANK" in os.environ:
        # Open MPI
        logger.debug("Detected Open MPI distributed environment")
        args.rank = int(os.environ["OMPI_COMM_WORLD_RANK"])
        args.world_size = int(os.environ["OMPI_COMM_WORLD_SIZE"])
        args.local_rank = int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])
    elif args.world_size > 1:
        # Other, by CLI
        logger.debug("Using distributed mode with CLI-provided parameters")
        if args.local_rank is None:
            raise RuntimeError("--local-rank is required for CLI-provided distributed launches")
    else:
        logger.debug("No distributed environment detected, running in single-process mode")
        args.rank = 0
        args.distributed = False
        if args.local_rank is None:
            args.local_rank = 0

        _maybe_set_device(args, device)
        return

    _maybe_set_device(args, device)

    args.distributed = args.world_size > 1
    if args.distributed is False:
        logger.info("World size is 1, not using distributed mode")
        return

    # Initialize process group
    logger.debug(f"Using {args.dist_backend} backend for distributed training")
    logger.info(f"Distributed init (rank {args.rank}), total {args.world_size}: {args.dist_url}")
    dist.init_process_group(
        backend=args.dist_backend,
        init_method=args.dist_url,
        world_size=args.world_size,
        rank=args.rank,
        device_id=torch.device("cuda", args.local_rank) if device.type == "cuda" else None,
    )

    # Synchronize all processes
    logger.debug("Synchronizing all processes...")
    dist.barrier()
    if is_local_primary(args) is False:
        logger.debug(f"Non-primary process (rank {args.rank}), disabling logging")
        disable_print()
        logging.disable(logging.WARNING)


def shutdown_distributed_mode(args: argparse.Namespace) -> None:
    if args.distributed is True:
        dist.destroy_process_group()


def disable_print() -> None:
    import builtins as __builtin__  # pylint: disable=import-outside-toplevel

    builtin_print = __builtin__.print

    def print(*args, **kwargs):  # type: ignore  # pylint: disable=redefined-builtin
        force = kwargs.pop("force", False)
        if force is True:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


def is_dist_available_and_initialized() -> bool:
    if dist.is_available() is False:
        return False
    if dist.is_initialized() is False:
        return False

    return True


class MoEExpertLoadAccumulator:
    """
    Accumulate MoE expert loads over micro-batches and apply one distributed bias update
    """

    def __init__(self) -> None:
        self._expert_loads: Optional[torch.Tensor] = None

    def add(self, expert_loads: torch.Tensor) -> None:
        if expert_loads.numel() == 0:
            return

        expert_loads = expert_loads.detach()
        if self._expert_loads is None:
            self._expert_loads = expert_loads.clone()
        else:
            self._expert_loads.add_(expert_loads)

    @torch.no_grad()  # type: ignore[untyped-decorator]
    def flush(self, update_expert_biases: Callable[[torch.Tensor], None]) -> None:
        if self._expert_loads is None:
            return

        if is_dist_available_and_initialized() is True:
            dist.all_reduce(self._expert_loads, op=dist.ReduceOp.SUM)

        update_expert_biases(self._expert_loads)
        self._expert_loads = None


def reduce_across_processes(value: torch.Tensor | float, device: torch.device, op: dist.ReduceOp) -> float:
    if is_dist_available_and_initialized() is False:
        return value

    value = to_tensor(value, device)
    dist.barrier()
    dist.all_reduce(value, op)

    return value.item()  # type: ignore[no-any-return]


def get_world_size() -> int:
    if is_dist_available_and_initialized() is False:
        return 1

    return dist.get_world_size()  # type: ignore[no-any-return]


def is_global_primary(args: argparse.Namespace) -> bool:
    return args.rank == 0  # type: ignore[no-any-return]


def is_local_primary(args: argparse.Namespace) -> bool:
    if is_dist_available_and_initialized() is False:
        return True

    return args.local_rank == 0  # type: ignore[no-any-return]


def save_training_checkpoint(
    args: argparse.Namespace,
    network_name: str,
    epoch: int,
    net: torch.nn.Module,
    signature: Any,
    class_to_idx: dict[str, int],
    rgb_stats: Any,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    scaler: Optional[torch.amp.grad_scaler.GradScaler],
    model_base: Optional[torch.nn.Module],
    *,
    fsdp_mode: bool = False,
    fsdp_model_state: Optional[dict[str, Any]] = None,
    external_config: Optional[dict[str, Any]] = None,
    external_backbone_config: Optional[dict[str, Any]] = None,
    **extra_states: Optional[dict[str, Any]],
) -> None:
    if fsdp_mode is True:
        if fsdp_model_state is not None:
            model_state = fsdp_model_state
        else:
            model_state = fsdp_utils.gather_full_model_state_dict(net)

        optimizer_state = None
        scheduler_state = None
        scaler_state = None
        model_base_state = None
        if optimizer is not None and scheduler is not None:
            optimizer_state = fsdp_utils.gather_full_optimizer_state_dict(net, optimizer)
            scheduler_state = scheduler.state_dict()
            if scaler is not None:
                scaler_state = scaler.state_dict()
            if model_base is not None:
                model_base_state = model_base.state_dict()

        if is_global_primary(args) is True:
            fs_ops.checkpoint_model_from_state_dicts(
                network_name,
                epoch,
                model_state,
                net.task,
                signature,
                class_to_idx,
                rgb_stats,
                optimizer_state,
                scheduler_state,
                scaler_state,
                model_base_state,
                external_config=external_config,
                external_backbone_config=external_backbone_config,
                **extra_states,
            )

        if is_dist_available_and_initialized() is True:
            dist.barrier()

    else:
        if is_global_primary(args) is True:
            fs_ops.checkpoint_model(
                network_name,
                epoch,
                net,
                signature,
                class_to_idx,
                rgb_stats,
                optimizer,
                scheduler,
                scaler,
                model_base,
                external_config=external_config,
                external_backbone_config=external_backbone_config,
                **extra_states,
            )


def init_training(
    args: argparse.Namespace, log: logging.Logger, *, cudnn_dynamic_size: bool = False
) -> tuple[torch.device, int, bool]:
    device = torch.device(args.device)

    available_cpus_before_init = get_available_cpu_count()
    init_distributed_mode(args, device)
    available_cpus = get_available_cpu_count()

    log.info(f"Starting training, birder version: {birder_version}, pytorch version: {torch.__version__}")

    log_git_info()

    if available_cpus < available_cpus_before_init:
        log.warning(
            f"CPU affinity decreased from {available_cpus_before_init} to {available_cpus} CPUs "
            "during distributed initialization"
        )

    cpu_budget = get_cpu_budget(available_cpus, args.distributed)
    if args.num_workers is None:
        host_cpus = os.cpu_count() or 1
        args.num_workers = get_auto_num_workers(host_cpus, cpu_budget)
        worker_selection = "auto"
    else:
        worker_selection = "explicit"

    log.info(
        f"Using {args.num_workers} dataloader workers ({worker_selection}, {available_cpus} available CPUs, "
        f"budget of {cpu_budget} per process)"
    )
    if args.num_workers > cpu_budget:
        log.warning(f"--num-workers {args.num_workers} exceeds the estimated per-process CPU budget of {cpu_budget}")

    if device.type == "cuda":
        device_id = torch.cuda.current_device()
    else:
        device_id = device.index or 0

    if args.use_deterministic_algorithms is True:
        log.debug("Turning on deterministic algorithms")
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = False

        torch.use_deterministic_algorithms(True)
    elif device.type == "cuda" and cudnn_dynamic_size is True:
        # Dynamic sizes: avoid per-size algorithm selection overhead.
        log.debug("Turning off cudnn")
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
    elif device.type == "cuda":
        log.debug("Turning on cudnn")
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True

    if args.seed is not None:
        set_random_seeds(args.seed + (args.resume_epoch or 0) * args.world_size + args.rank)

    if args.non_interactive is True or is_global_primary(args) is False:
        disable_tqdm = True
    elif bool(os.environ.get("TQDM_DISABLE")) is True:
        disable_tqdm = True
    elif sys.stderr.isatty() is False:
        disable_tqdm = True
    else:
        disable_tqdm = False

    configure_torch_compiler(args)

    # Enable or disable the autograd anomaly detection.
    torch.autograd.set_detect_anomaly(args.grad_anomaly_detection)

    return (device, device_id, disable_tqdm)


###############################################################################
# Utility Functions
###############################################################################


def linear_scheduler(
    base_value: float, final_value: float, total_steps: int, anneal_end_step: Optional[int] = None
) -> list[float]:
    """
    Create a linear schedule with an optional early plateau

    Values are indexed by completed step, starting at step zero. The schedule reaches final_value at
    anneal_end_step and remains there for all subsequent steps.

    Parameters
    ----------
    base_value
        Value at step zero.
    final_value
        Value at and after the annealing end step.
    total_steps
        Number of values in the schedule, including step zero. Must be at least two.
    anneal_end_step
        Step at which the schedule reaches final_value. If not set, use the last scheduled step.

    Returns
    -------
    Scheduler values indexed by completed step.
    """

    if total_steps < 2:
        raise ValueError("total_steps must be at least two")
    if anneal_end_step is None:
        anneal_end_step = total_steps - 1
    if anneal_end_step <= 0:
        raise ValueError("anneal_end_step must be positive")

    steps = np.minimum(np.arange(total_steps), anneal_end_step)
    schedule = base_value + (final_value - base_value) * (steps / anneal_end_step)

    return schedule.tolist()  # type: ignore[no-any-return]


def cosine_scheduler(
    base_value: float,
    final_value: float,
    epochs: int,
    warmup_epochs: float,
    iter_per_epoch: int,
    start_warmup_value: float = 0.0,
    cosine_fraction: float = 1.0,
) -> list[float]:
    """
    Create a learning rate schedule with linear warmup followed by cosine annealing

    The schedule consists of two phases:
    1. Linear warmup: linearly increases from start_warmup_value to base_value
    2. Cosine annealing: follows cosine decay from base_value to final_value

    Parameters
    ----------
    base_value
        Peak value after warmup phase (start of cosine decay).
    final_value
        Final value at the end of training.
    epochs
        Total number of training epochs.
    warmup_epochs
        Number of epochs for warmup phase. Can be fractional (e.g., 0.5 for half epoch).
    iter_per_epoch
        Number of iterations per epoch.
    start_warmup_value
        Starting value for warmup phase.
    cosine_fraction
        Fraction of the cosine half-period to use (default 1.0 = full cosine decay).
        Values less than 1.0 result in a shallower decay that does not reach final_value.

    Returns
    -------
    Scheduler values for each iteration. Length equals epochs * iter_per_epoch.
    """

    if warmup_epochs >= epochs:
        raise ValueError(f"warmup_epochs ({warmup_epochs}) must be less than epochs ({epochs})")
    if epochs <= 0 or iter_per_epoch <= 0:
        raise ValueError("epochs and iter_per_epoch must be positive")
    if warmup_epochs < 0:
        raise ValueError("warmup_epochs must be non-negative")

    total_iterations = epochs * iter_per_epoch
    warmup_iterations = int(warmup_epochs * iter_per_epoch)
    cosine_iterations = total_iterations - warmup_iterations

    warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iterations, endpoint=False)
    iters = np.arange(cosine_iterations)
    cosine_schedule = final_value + 0.5 * (base_value - final_value) * (
        1 + np.cos(np.pi * cosine_fraction * iters / len(iters))
    )

    schedule = np.concatenate((warmup_schedule, cosine_schedule))
    assert len(schedule) == total_iterations

    return schedule.tolist()  # type: ignore[no-any-return]


def _lr_batch_ratio(args: argparse.Namespace) -> float:
    ratio: float = args.batch_size * args.grad_accum_steps * args.world_size / args.lr_scale
    if args.lr_scale_type == "sqrt":
        ratio = ratio**0.5

    return ratio


def scale_lr(args: argparse.Namespace) -> float:
    lr: float = args.lr
    logger.debug(f"Learning rate before scaling: {lr}")
    if args.lr_scale is not None:
        lr = lr * _lr_batch_ratio(args)
        logger.info(f"Adjusted learning rate to: {lr}")

    return lr


def scale_optional_lr(args: argparse.Namespace, lr: Optional[float]) -> Optional[float]:
    """
    Scale an optional absolute learning rate (e.g., --bias-lr or --backbone-lr) like the base learning rate
    """

    if lr is None or args.lr_scale is None:
        return lr

    scaled_lr = lr * _lr_batch_ratio(args)
    logger.info(f"Adjusted learning rate {lr} to: {scaled_lr}")

    return scaled_lr


def log_git_info() -> None:
    cwd = os.path.dirname(os.path.abspath(__file__))

    def _run(command: list[str]) -> str:
        try:
            return (
                subprocess.check_output(command, cwd=cwd, stderr=subprocess.DEVNULL)  # nosec # only hard-coded args
                .decode("ascii")
                .strip()
            )
        except Exception:  # pylint: disable=broad-exception-caught
            return "N/A"

    sha = _run(["git", "rev-parse", "HEAD"])
    status = "unclean" if _run(["git", "diff-index", "HEAD"]) else "clean"
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])

    logger.info(f"[GIT] sha: {sha}, status: {status}, branch: {branch}")


def training_log_name(network: str, device: torch.device) -> str:
    timestamp = datetime.now().replace(microsecond=0)
    if is_dist_available_and_initialized() is True:
        posix_ts = timestamp.timestamp()
        posix_ts_t = torch.tensor(posix_ts, dtype=torch.float64, device=device)
        dist.broadcast(posix_ts_t, src=0, async_op=False)
        posix_ts = posix_ts_t.item()
        timestamp = datetime.fromtimestamp(posix_ts)

    iso_timestamp = timestamp.strftime("%Y-%m-%dT%H%M%S")
    return f"{network}__{iso_timestamp}"


def training_log_path(network_name: str, device: torch.device, experiment: Optional[str]) -> Path:
    log_name = training_log_name(network_name, device)
    if experiment is not None:
        log_dir = settings.TRAINING_RUNS_PATH.joinpath(experiment)
        log_dir.mkdir(parents=True, exist_ok=True)
    else:
        log_dir = settings.TRAINING_RUNS_PATH

    return log_dir.joinpath(log_name)


###############################################################################
# Training Script Composition Helpers
###############################################################################


def normalize_stop_epoch(epochs: int, stop_epoch: Optional[int]) -> int:
    if stop_epoch is None:
        return epochs

    return stop_epoch + 1


def make_training_args_payload(args: argparse.Namespace) -> dict[str, Any]:
    """
    Build the payload persisted as training_args.json
    """

    return {
        "birder_version": birder_version,
        "pytorch_version": torch.__version__,
        "cmdline": " ".join(sys.argv),
        **vars(args),
    }


def write_training_args_json(path: Path, args: argparse.Namespace) -> None:
    with open(path.joinpath("training_args.json"), "w", encoding="utf-8") as handle:
        json.dump(make_training_args_payload(args), handle, indent=2)


def write_training_data_json(path: Path, payload: dict[str, Any]) -> None:
    with open(path.joinpath("training_data.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def setup_file_logging(log_file_path: str | Path) -> logging.Handler:
    file_handler = logging.FileHandler(log_file_path)
    formatter = logging.Formatter(fmt="{message}", style="{")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(settings.LOG_LEVEL)

    birder_logger = logging.getLogger("birder")
    birder_logger.addHandler(file_handler)

    return file_handler


@contextlib.contextmanager
def single_handler_logging(
    target_logger: logging.Logger, target_handler: logging.Handler, enabled: bool = True
) -> Generator[logging.Logger, None, None]:
    """
    Temporarily use only a specific handler for logging

    Parameters
    ----------
    target_logger
        The logger to modify.
    target_handler
        The handler to keep (all others will be temporarily removed).
    enabled
        If False, acts as a no-op and yields the original logger unchanged.

    Yields
    ------
    The logger object, either modified to use only the target handler
    (if enabled=True) or unchanged (if enabled=False).

    Examples
    --------
    >>> with single_handler_logging(logger, file_handler, enabled=file_only_logging) as log:
    ...     log.info("This only goes to the target handler")
    """

    if enabled is False:
        yield target_logger
        return

    # Store original state
    original_handlers = list(target_logger.handlers)
    original_propagate = target_logger.propagate

    # Remove all handlers
    for handler in original_handlers:
        target_logger.removeHandler(handler)

    target_logger.addHandler(target_handler)

    # Disable propagation to parent loggers
    target_logger.propagate = False

    try:
        yield target_logger
    finally:
        # Restore all handlers in the original order
        target_logger.removeHandler(target_handler)
        for handler in original_handlers:
            target_logger.addHandler(handler)

        target_logger.propagate = original_propagate


def get_grad_norm(parameters: Iterator[torch.Tensor], norm_type: float = 2.0) -> float:
    filtered_parameters = list(filter(lambda p: p.grad is not None, parameters))
    norm_type = float(norm_type)
    total_norm: float = 0.0
    for p in filtered_parameters:
        param_norm = p.grad.data.norm(norm_type)
        total_norm += param_norm.item() ** norm_type

    total_norm = total_norm ** (1.0 / norm_type)

    return total_norm


def freeze_batchnorm2d(module: torch.nn.Module) -> torch.nn.Module:
    """
    Referenced from https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/norm_act.py#L251
    """

    res = module
    if isinstance(module, (torch.nn.modules.batchnorm.BatchNorm2d, torch.nn.modules.batchnorm.SyncBatchNorm)):
        res = FrozenBatchNorm2d(module.num_features)
        res.num_features = module.num_features
        res.affine = module.affine
        if module.affine is True:
            res.weight.data = module.weight.data.clone().detach()
            res.bias.data = module.bias.data.clone().detach()

        res.running_mean.data = module.running_mean.data
        res.running_var.data = module.running_var.data
        res.eps = module.eps
    else:
        for name, child in module.named_children():
            new_child = freeze_batchnorm2d(child)
            if new_child is not child:
                res.add_module(name, new_child)

    return res


def disable_dropout(module: torch.nn.Module) -> None:
    """
    Disable dropout, stochastic depth and DropBlock in-place, without changing the train / eval mode
    """

    for m in module.modules():
        if isinstance(m, (torch.nn.modules.dropout._DropoutNd, StochasticDepth, DropBlock2d)):
            m.p = 0.0


def replace_module(
    module: torch.nn.Module,
    from_module: type[torch.nn.Module] | tuple[type[torch.nn.Module], ...],
    to_module: type[torch.nn.Module],
) -> torch.nn.Module:
    res = module
    if isinstance(module, from_module):
        res = to_module()
    else:
        for name, child in module.named_children():
            new_child = replace_module(child, from_module, to_module)
            if new_child is not child:
                res.add_module(name, new_child)

    return res
