"""
DINO v2, adapted from
https://github.com/facebookresearch/dinov2/blob/main/dinov2/train/ssl_meta_arch.py

Paper "DINOv2: Learning Robust Visual Features without Supervision", https://arxiv.org/abs/2304.07193
"""

# Reference license: Apache-2.0

import argparse
import logging
import math
import random
import sys
import time
from collections.abc import Callable
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchinfo
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.datasets.folder import IMG_EXTENSIONS
from torchvision.transforms import v2
from tqdm import tqdm

from birder.common import cli
from birder.common import fs_ops
from birder.common import fsdp_utils
from birder.common import training_cli
from birder.common import training_utils
from birder.common.lib import format_duration
from birder.common.lib import get_mim_network_name
from birder.common.lib import get_network_name
from birder.common.masking import BlockMasking
from birder.conf import settings
from birder.data.dataloader.webdataset import make_wds_loader
from birder.data.datasets.directory import get_image_loader
from birder.data.datasets.directory import make_image_dataset
from birder.data.datasets.fake import FakeDataWithPaths
from birder.data.datasets.webdataset import WDSImageDecoder
from birder.data.datasets.webdataset import make_wds_dataset
from birder.data.datasets.webdataset import prepare_wds_args
from birder.data.datasets.webdataset import wds_args_from_info
from birder.data.transforms.classification import RGBType
from birder.data.transforms.classification import get_rgb_stats
from birder.model_registry import Task
from birder.model_registry import registry
from birder.net.base import MaskedTokenRetentionMixin
from birder.net.base import get_moe_spec
from birder.net.base import get_signature
from birder.net.ssl.base import get_ssl_signature
from birder.net.ssl.dino_v2 import DINOLoss
from birder.net.ssl.dino_v2 import DINOv2Student
from birder.net.ssl.dino_v2 import DINOv2Teacher
from birder.net.ssl.dino_v2 import KoLeoLoss
from birder.net.ssl.dino_v2 import iBOTPatchLoss

logger = logging.getLogger(__name__)

ImageLoader = Callable[[str], Any]
ImageTransform = Callable[[Any], dict[str, list[torch.Tensor]]]
TransformFactory = Callable[[argparse.Namespace], ImageTransform]


@dataclass(frozen=True)
class TrainOverrides:
    training_transform: Optional[TransformFactory] = None
    image_loader: Optional[ImageLoader] = None
    wds_image_decoder: Optional[WDSImageDecoder] = None


class DINOv2BlockMasking(BlockMasking):
    def _generate(self, num_masking_patches: int) -> torch.Tensor:  # pylint: disable=arguments-renamed
        mask = torch.zeros(*self.get_shape(), dtype=torch.bool)
        mask_count = 0
        while mask_count < num_masking_patches:
            max_mask_patches = num_masking_patches - mask_count
            max_mask_patches = min(max_mask_patches, self.max_num_patches)

            delta = self._mask(mask, max_mask_patches)
            if delta == 0:
                break

            mask_count += delta

        return mask

    def _generate_naflex(self, batch_size: int, grid_sizes: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class TrainTransform:
    def __init__(
        self,
        global_transform: Callable[..., torch.Tensor],
        crop_size: tuple[int, int],
        rgv_values: RGBType,
        local_crops_number: int,
    ) -> None:
        self.global_transform = global_transform
        self.local_crops_number = local_crops_number

        # Local small crops
        mean = rgv_values["mean"]
        std = rgv_values["std"]
        self.local_transform = v2.Compose(
            [
                v2.PILToTensor(),
                v2.RandomResizedCrop(crop_size, scale=(0.1, 0.35), interpolation=v2.InterpolationMode.BICUBIC),
                v2.RandomHorizontalFlip(p=0.5),
                v2.RandomApply([v2.ColorJitter(brightness=0.25, contrast=0.15, hue=0.04)], p=0.8),
                v2.RandomApply([v2.GaussianBlur(kernel_size=(3, 3), sigma=(0.5, 1.2))], p=0.5),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=mean, std=std),
            ]
        )

    def __call__(self, image: Any) -> dict[str, list[torch.Tensor]]:
        output = {}
        output["global_crops"] = [self.global_transform(image), self.global_transform(image)]

        local_crops = []
        for _ in range(self.local_crops_number):
            local_crops.append(self.local_transform(image))

        output["local_crops"] = local_crops

        return output


class TrainCollator:
    def __init__(
        self,
        mask_generator: DINOv2BlockMasking,
        seq_len: int,
        mask_probability: float,
        mask_ratio_tuple: tuple[float, float],
    ) -> None:
        self.mask_generator = mask_generator
        self.seq_len = seq_len
        self.mask_probability = mask_probability
        self.mask_ratio_tuple = mask_ratio_tuple

    def __call__(self, batch: Any) -> dict[str, Any]:
        n_global_crops = len(batch[0][1]["global_crops"])
        n_local_crops = len(batch[0][1]["local_crops"])

        collated_global_crops = torch.stack([s[1]["global_crops"][i] for i in range(n_global_crops) for s in batch])
        collated_local_crops = torch.stack([s[1]["local_crops"][i] for i in range(n_local_crops) for s in batch])

        B = len(collated_global_crops)
        N = self.seq_len
        n_samples_masked = int(B * self.mask_probability)
        probs = torch.linspace(*self.mask_ratio_tuple, n_samples_masked + 1)
        upper_bound = 0
        masks_list = []
        for i in range(0, n_samples_masked):
            prob_min = probs[i]
            prob_max = probs[i + 1]
            masks_list.append(self.mask_generator(int(N * random.uniform(prob_min, prob_max))))
            upper_bound += int(N * prob_max)

        for i in range(n_samples_masked, B):
            masks_list.append(self.mask_generator(0))

        random.shuffle(masks_list)

        collated_masks = torch.stack(masks_list).flatten(1).to(torch.bool)
        mask_indices_list = collated_masks.flatten().nonzero().flatten()

        per_sample_weight = collated_masks.sum(dim=-1, dtype=torch.float32).clamp_min_(1.0).reciprocal_()
        masks_weight = per_sample_weight.unsqueeze(-1).expand_as(collated_masks)[collated_masks]

        return {
            "collated_global_crops": collated_global_crops,
            "collated_local_crops": collated_local_crops,
            "collated_masks": collated_masks,
            "mask_indices_list": mask_indices_list,
            "masks_weight": masks_weight,
            "upper_bound": upper_bound,
        }


def _dino_v2_fsdp_wrap_modules(
    module: DINOv2Student | DINOv2Teacher, args: argparse.Namespace
) -> list[torch.nn.Module]:
    backbone = module.backbone

    # Only backbone sub-modules are wrapped, heads are small and get wrapped with the root
    if args.fsdp_wrap_policy == "stages":
        matched_modules = fsdp_utils.modules_from_stages(backbone)
        if len(matched_modules) == 0:
            logger.warning("FSDP stages policy did not match any returned stage module on backbone")

        logger.info(f"FSDP wrap modules resolved: {len(matched_modules)}")
        return matched_modules

    if args.fsdp_wrap_policy == "min-num-params":
        min_num_params = int(args.fsdp_wrap_min_num_params * 1_000_000)
        matched_modules = fsdp_utils.modules_from_min_num_params(backbone, min_num_params=min_num_params)
        if len(matched_modules) == 0:
            logger.warning(
                f"FSDP min-num-params policy with threshold {args.fsdp_wrap_min_num_params:g}M "
                "did not match any module on backbone"
            )

        logger.info(f"FSDP wrap modules resolved: {len(matched_modules)}")
        return matched_modules

    block_group_regex = getattr(backbone, "block_group_regex", None)
    if block_group_regex is None:
        logger.warning("No block_group_regex on backbone, using root-only FSDP")
        return []

    matched_modules = fsdp_utils.modules_from_block_group_regex(backbone, block_group_regex)
    if len(matched_modules) == 0:
        logger.warning(f"FSDP wrap regex '{block_group_regex}' did not match any module on backbone")

    logger.info(f"FSDP wrap modules resolved: {len(matched_modules)}")
    return matched_modules


def train(args: argparse.Namespace, overrides: Optional[TrainOverrides] = None) -> None:
    if overrides is None:
        overrides = TrainOverrides()

    #
    # Initialize
    #
    device, device_id, disable_tqdm = training_utils.init_training(args, logger)
    fsdp_mode = fsdp_utils.is_fsdp_mode(args)

    if args.size is None:
        args.size = registry.get_default_size(args.network)

    logger.info(f"Using size={args.size}")

    batch_size: int = args.batch_size
    grad_accum_steps: int = args.grad_accum_steps
    logger.debug(f"Effective batch size = {batch_size * grad_accum_steps * args.world_size}")

    begin_epoch = 1
    epochs = args.epochs + 1
    args.stop_epoch = training_utils.normalize_stop_epoch(epochs, args.stop_epoch)

    #
    # Initialize network
    #
    model_dtype: torch.dtype = getattr(torch, args.model_dtype)
    sample_shape = (batch_size, args.channels, *args.size)  # B, C, H, W
    backbone_name = get_network_name(args.network, tag="dino-v2")
    if args.tag is not None:
        backbone_name = f"{backbone_name}-{args.tag}"

    network_name = get_mim_network_name("dino_v2", encoder=args.network, tag=args.tag)

    student_backbone = registry.net_factory(args.network, 0, sample_shape[1], config=args.model_config, size=args.size)
    if args.model_config is not None:
        teacher_model_config = args.model_config.copy()
        teacher_model_config.update({"drop_path_rate": 0.0})
    else:
        teacher_model_config = {"drop_path_rate": 0.0}

    teacher_backbone = registry.net_factory(
        args.network, 0, sample_shape[1], config=teacher_model_config, size=args.size
    )
    student_backbone.set_dynamic_size()
    if args.ibot_separate_head is False:
        args.ibot_out_dim = args.dino_out_dim

    student = DINOv2Student(
        student_backbone,
        config={
            "dino_out_dim": args.dino_out_dim,
            "use_bn": False,
            "num_layers": args.dino_head_layers,
            "hidden_dim": args.dino_head_hidden_dim,
            "head_bottleneck_dim": args.head_bottleneck_dim,
            "ibot_separate_head": args.ibot_separate_head,
            "ibot_out_dim": args.ibot_out_dim,
            "image_embedding_norm": args.image_embedding_norm,
        },
    )
    teacher = DINOv2Teacher(
        teacher_backbone,
        config={
            "dino_out_dim": args.dino_out_dim,
            "use_bn": False,
            "num_layers": args.dino_head_layers,
            "hidden_dim": args.dino_head_hidden_dim,
            "head_bottleneck_dim": args.head_bottleneck_dim,
            "ibot_separate_head": args.ibot_separate_head,
            "ibot_out_dim": args.ibot_out_dim,
            "image_embedding_norm": args.image_embedding_norm,
        },
    )
    teacher.load_state_dict(student.state_dict())
    teacher.eval()

    dino_loss = DINOLoss(args.dino_out_dim, student_temp=0.1, center_momentum=0.9, queue_size=args.sinkhorn_queue_size)
    koleo_loss = KoLeoLoss()
    ibot_patch_loss = iBOTPatchLoss(
        args.ibot_out_dim, student_temp=0.1, center_momentum=0.9, queue_size=args.ibot_sinkhorn_queue_size
    )

    net = torch.nn.ModuleDict(
        {
            "student": student,
            "teacher": teacher,
            "dino_loss": dino_loss,
            "koleo_loss": koleo_loss,
            "ibot_patch_loss": ibot_patch_loss,
        }
    )
    net.task = teacher.task

    if args.resume_epoch is not None:
        begin_epoch = args.resume_epoch + 1
        net, training_states = fs_ops.load_simple_checkpoint(
            device, net, network_name, epoch=args.resume_epoch, strict=not args.non_strict_weights
        )
        student = net["student"]
        teacher = net["teacher"]
        dino_loss = net["dino_loss"]
        koleo_loss = net["koleo_loss"]
        ibot_patch_loss = net["ibot_patch_loss"]

    else:
        training_states = fs_ops.TrainingStates.empty()

    resized_param_names: list[str] = []
    if args.adapt_size is not None:
        logger.info(f"Adapting size from {args.size} to {args.adapt_size}")
        resized_param_names = [
            f"student.backbone.{param_name}"
            for param_name in fs_ops.adjust_size_and_get_replaced(student.backbone, args.adapt_size)
        ]
        teacher.backbone.adjust_size(args.adapt_size)
        args.size = args.adapt_size
        sample_shape = (batch_size, args.channels, *args.size)  # B, C, H, W

    assert isinstance(student_backbone, MaskedTokenRetentionMixin)
    assert isinstance(net, torch.nn.Module)

    net.to(device, dtype=model_dtype)
    if args.freeze_bn is True:
        student = training_utils.freeze_batchnorm2d(student)
        teacher = training_utils.freeze_batchnorm2d(teacher)
    elif args.sync_bn is True and args.distributed is True:
        student = torch.nn.SyncBatchNorm.convert_sync_batchnorm(student)
        teacher = torch.nn.SyncBatchNorm.convert_sync_batchnorm(teacher)

    # Each rank averages its own BatchNorm running statistics into the teacher
    # if args.distributed is True and any(
    #     isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and not isinstance(m, torch.nn.SyncBatchNorm)
    #     for m in student.backbone.modules()
    # ):
    #     logger.warning("Teacher BatchNorm statistics may differ slightly across ranks")

    if args.fast_matmul is True or args.amp is True:
        torch.set_float32_matmul_precision("high")

    if args.grad_checkpointing is True:
        student.set_grad_checkpointing(
            segments=args.grad_checkpointing_segments, preserve_rng_state=args.grad_checkpointing_preserve_rng_state
        )

    if fsdp_mode is True:
        fsdp_mesh = init_device_mesh(device.type, (args.world_size,), mesh_dim_names=("dp",))

        student_wrap_modules = _dino_v2_fsdp_wrap_modules(student, args)
        student = fsdp_utils.setup_fsdp(student, args, device, wrap_modules=student_wrap_modules, mesh=fsdp_mesh)

        teacher_wrap_modules = _dino_v2_fsdp_wrap_modules(teacher, args)
        teacher = fsdp_utils.setup_fsdp(
            teacher, args, device, wrap_modules=teacher_wrap_modules, mesh=fsdp_mesh, reshard_after_forward=True
        )

        net["student"] = student
        net["teacher"] = teacher

    # Compile networks
    teacher_compile_flag = args.compile is True or args.compile_teacher is True
    if args.compile is True:
        student = torch.compile(student, fullgraph=args.compile_fullgraph, mode=args.compile_mode)
        teacher = torch.compile(teacher, fullgraph=args.compile_fullgraph, mode=args.compile_mode)
        dino_loss.sinkhorn_normalizer.compile(fullgraph=args.compile_fullgraph, mode=args.compile_mode)
        dino_loss = torch.compile(dino_loss, fullgraph=args.compile_fullgraph, mode=args.compile_mode)
        koleo_loss = torch.compile(koleo_loss, fullgraph=args.compile_fullgraph, mode=args.compile_mode)
        ibot_patch_loss.sinkhorn_normalizer.compile(fullgraph=args.compile_fullgraph, mode=args.compile_mode)
        ibot_patch_loss = torch.compile(ibot_patch_loss, fullgraph=args.compile_fullgraph, mode=args.compile_mode)
    elif args.compile_teacher is True:
        teacher = torch.compile(teacher, fullgraph=args.compile_fullgraph, mode=args.compile_mode)

    #
    # Data
    #
    rgb_stats = get_rgb_stats(args.rgb_mode, args.rgb_mean, args.rgb_std)
    logger.debug(f"Using RGB stats: {rgb_stats}")

    mask_size = (args.size[0] // student_backbone.max_stride, args.size[1] // student_backbone.max_stride)
    seq_len = mask_size[0] * mask_size[1]

    mask_generator = DINOv2BlockMasking(
        mask_size, min_num_patches=4, max_num_patches=mask_size[0] * mask_size[1] // 2, min_aspect=0.33, max_aspect=3.33
    )
    if overrides.training_transform is not None:
        training_transform = overrides.training_transform(args)
    else:
        training_transform = TrainTransform(
            training_utils.get_training_transform(args), args.local_crop_size, rgb_stats, args.local_crops_number
        )

    collator = TrainCollator(
        mask_generator, seq_len=seq_len, mask_probability=args.ibot_mask_probability, mask_ratio_tuple=(0.1, 0.5)
    )

    n_local_crops = args.local_crops_number
    n_global_crops = 2
    ibot_loss_scale = 1.0 / n_global_crops

    if args.use_fake_data is True:
        logger.warning("Using fake data")
        training_dataset = FakeDataWithPaths(
            10000, (args.channels, *args.size), num_classes=10, transform=training_transform
        )

    elif args.wds is True:
        if overrides.wds_image_decoder is not None:
            wds_image_decoder = overrides.wds_image_decoder
        else:
            wds_image_decoder = args.img_loader

        wds_path: str | list[str]
        if args.wds_info is not None:
            wds_path, dataset_size = wds_args_from_info(args.wds_info, args.wds_split)
            if args.wds_size is not None:
                dataset_size = args.wds_size
        else:
            wds_path, dataset_size = prepare_wds_args(
                args.data_path[0], args.wds_size, device, select_suffix=IMG_EXTENSIONS
            )

        training_dataset = make_wds_dataset(
            wds_path,
            dataset_size=dataset_size,
            shuffle=True,
            samples_names=True,
            transform=training_transform,
            image_decoder=wds_image_decoder,
            channels=args.channels,
            cls_key=None,
            cache_dir=args.wds_cache_dir,
        )

    else:
        if overrides.image_loader is not None:
            image_loader = overrides.image_loader
        else:
            image_loader = get_image_loader(args.img_loader, args.channels)

        training_dataset = make_image_dataset(
            args.data_path,
            {},
            transforms=training_transform,
            loader=image_loader,
        )

    logger.info(f"Using device {device}:{device_id}")
    logger.info(f"Training dataset has {len(training_dataset):,} samples")

    # Data loaders and samplers
    virtual_epoch_mode = args.steps_per_epoch is not None
    train_sampler, _ = training_utils.get_samplers(
        args, training_dataset, validation_dataset=None, device=device, infinite=virtual_epoch_mode
    )

    if args.wds is True:
        training_loader = make_wds_loader(
            training_dataset,
            batch_size,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            collate_fn=collator,
            world_size=args.world_size,
            pin_memory=args.pin_memory,
            drop_last=args.drop_last,
            persistent_workers=args.persistent_workers,
            shuffle=False,
            infinite=virtual_epoch_mode,
        )

    else:
        training_loader = DataLoader(
            training_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            collate_fn=collator,
            pin_memory=args.pin_memory,
            drop_last=args.drop_last,
            persistent_workers=args.persistent_workers,
        )

    if virtual_epoch_mode is True:
        optimizer_steps_per_epoch = args.steps_per_epoch
        epoch_num_batches = args.steps_per_epoch * grad_accum_steps
        epoch_samples = epoch_num_batches * batch_size * args.world_size
        logger.debug(f"Virtual epoch has {epoch_samples:,} samples")
    else:
        optimizer_steps_per_epoch = math.ceil(len(training_loader) / grad_accum_steps)
        epoch_num_batches = len(training_loader)
        epoch_samples = len(training_dataset)

    last_batch_idx = epoch_num_batches - 1
    last_accum_steps = epoch_num_batches % grad_accum_steps
    if last_accum_steps == 0:
        last_accum_steps = grad_accum_steps

    last_accum_start_idx = epoch_num_batches - last_accum_steps
    logger.debug(
        f"Epoch has {epoch_num_batches} iterations ({optimizer_steps_per_epoch} steps), "
        f"virtual mode={virtual_epoch_mode}"
    )
    training_epochs = max(0, args.stop_epoch - begin_epoch)

    # Approximate total: does not account for --drop-last or sampler padding
    logger.info(f"Training will process {epoch_samples * training_epochs:,} samples over {training_epochs} epochs")

    #
    # Optimizer, learning rate scheduler and training parameter groups
    #

    # There is no backpropagation through the teacher
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Learning rate scaling
    lr = training_utils.scale_lr(args)

    # Training parameter groups
    custom_keys_weight_decay = training_utils.get_wd_custom_keys(args)
    parameters = training_utils.optimizer_parameter_groups(
        net,
        args.wd,
        base_lr=lr,
        norm_weight_decay=args.norm_wd,
        custom_keys_weight_decay=custom_keys_weight_decay,
        custom_layer_weight_decay=args.custom_layer_wd,
        layer_decay=args.layer_decay,
        backbone_layer_decay=args.backbone_layer_decay,
        layer_decay_min_scale=args.layer_decay_min_scale,
        layer_decay_no_opt_scale=args.layer_decay_no_opt_scale,
        bias_lr=training_utils.scale_optional_lr(args, args.bias_lr),
        backbone_prefix="student.backbone",
        custom_layer_lr_scale=args.custom_layer_lr_scale,
    )

    if args.lr_scheduler_update == "epoch":
        step_update = False
        scheduler_steps_per_epoch = 1
    elif args.lr_scheduler_update == "step":
        step_update = True
        scheduler_steps_per_epoch = optimizer_steps_per_epoch
    else:
        raise ValueError("Unsupported lr_scheduler_update")

    # Optimizer and learning rate scheduler
    optimizer = training_utils.get_optimizer(parameters, lr, args)
    scheduler = training_utils.get_scheduler(optimizer, scheduler_steps_per_epoch, args)
    if args.compile_opt is True:
        optimizer.step = torch.compile(optimizer.step, fullgraph=False)

    # Teacher momentum, temperature and weight decay schedule
    momentum_schedule = training_utils.cosine_scheduler(args.momentum_teacher, 1.0, args.epochs, 0, epoch_num_batches)
    teacher_temp_schedule = training_utils.cosine_scheduler(
        args.teacher_temp,
        args.teacher_temp,
        args.epochs,
        args.warmup_teacher_temp_epochs,
        epoch_num_batches,
        args.warmup_teacher_temp,
    )
    if args.wd_end is not None:
        wd_schedule = training_utils.cosine_scheduler(args.wd, args.wd_end, args.epochs, 0, epoch_num_batches)
    else:
        wd_schedule = None

    # Gradient scaler and AMP related tasks
    scaler, amp_dtype = training_utils.get_amp_scaler(device, args.amp, args.amp_dtype)

    if amp_dtype is not None and (args.sinkhorn_queue_size is not None or args.ibot_sinkhorn_queue_size is not None):
        if args.sinkhorn_queue_size is not None:
            assert dino_loss.sinkhorn_queue is not None
            dino_loss.sinkhorn_queue.to(amp_dtype)
        if args.ibot_sinkhorn_queue_size is not None:
            assert ibot_patch_loss.sinkhorn_queue is not None
            ibot_patch_loss.sinkhorn_queue.to(amp_dtype)

        logger.debug(f"Using {amp_dtype} storage for Sinkhorn queues")

    # The same seed on all ranks keeps replicated tensors identical (on identical device types),
    # the resume epoch offset gives each resumed session a fresh rounding stream
    teacher_stochastic_rounding = args.no_teacher_stochastic_rounding is False
    teacher_ema_generator: Optional[torch.Generator] = None
    teacher_buffer_ema_generator: Optional[torch.Generator] = None
    if teacher_stochastic_rounding is True:
        teacher_seed = (args.seed or 0) + (args.resume_epoch or 0)

        # Buffers (and DDP parameter replicas) are identical on all ranks, so they share one rounding stream
        teacher_buffer_ema_generator = torch.Generator(device=device).manual_seed(teacher_seed)
        teacher_ema_generator = teacher_buffer_ema_generator
        if fsdp_mode is True:
            # FSDP parameters are sharded, so each rank gets its own rounding stream
            # (CPU offload keeps the sharded parameters on the CPU)
            param_device = torch.device("cpu") if args.fsdp_offload_policy == "cpu" else device
            param_seed = teacher_seed * args.world_size + args.rank
            teacher_ema_generator = torch.Generator(device=param_device).manual_seed(param_seed)

    # Load states
    if args.load_states is True:
        if fsdp_mode is True:
            # The last layer has no optimizer state when the checkpoint was saved during its freeze
            fsdp_utils.load_full_optimizer_state_dict(
                net,
                optimizer,
                training_states.optimizer_state,  # type: ignore[arg-type]
                allow_missing_state=lambda fqn: "dino_head.last_layer" in fqn or "ibot_head.last_layer" in fqn,
            )
        else:
            optimizer.load_state_dict(training_states.optimizer_state)

        training_utils.reset_optimizer_states(optimizer, net, resized_param_names)

        scheduler.load_state_dict(training_states.scheduler_state)
        if scaler is not None:
            scaler.load_state_dict(training_states.scaler_state)

    elif args.load_scheduler is True:
        scheduler.load_state_dict(training_states.scheduler_state)
        last_lrs = scheduler.get_last_lr()
        for g, last_lr in zip(optimizer.param_groups, last_lrs):
            g["lr"] = last_lr

    last_lr = float(max(scheduler.get_last_lr()))
    if args.plot_lr is True:
        logger.info("Fast forwarding scheduler...")
        optimizer.step()
        lrs = []
        for _ in range(begin_epoch, epochs):
            for _ in range(scheduler_steps_per_epoch):
                lrs.append(float(max(scheduler.get_last_lr())))
                scheduler.step()

        plt.plot(
            np.linspace(begin_epoch, epochs, scheduler_steps_per_epoch * (epochs - begin_epoch), endpoint=False), lrs
        )
        plt.show()
        raise SystemExit(0)

    #
    # Distributed (DDP)
    #

    student_without_ddp = student
    no_sync_cm = nullcontext
    if args.distributed is True and fsdp_mode is False:
        student = torch.nn.parallel.DistributedDataParallel(
            student,
            device_ids=training_utils.get_ddp_device_ids(device, device_id),
            find_unused_parameters=args.find_unused_parameters,
            broadcast_buffers=not args.no_broadcast_buffers,
        )
        training_utils.register_ddp_comm_hook(student, args.ddp_comm_dtype)
        no_sync_cm = student.no_sync
        student_without_ddp = student.module

        # The teacher is not wrapped by DDP, start all ranks from rank 0's teacher
        fsdp_utils.sync_module_states(teacher)

    model_to_save = net
    if teacher_compile_flag is True and hasattr(model_to_save["teacher"], "_orig_mod") is True:
        model_to_save["teacher"] = model_to_save["teacher"]._orig_mod
    if args.compile is True and hasattr(model_to_save["student"], "_orig_mod") is True:
        model_to_save["student"] = model_to_save["student"]._orig_mod

    #
    # Misc
    #

    # Print network summary
    net_for_info = teacher
    if teacher_compile_flag is True and hasattr(teacher, "_orig_mod") is True:
        net_for_info = teacher._orig_mod

    if args.no_summary is False:
        mask_indices_list = torch.tensor([0, 1])
        upper_bound = 3
        summary = torchinfo.summary(
            net_for_info,
            device=device,
            input_data={
                "x": torch.rand(sample_shape, dtype=model_dtype),
                "n_crops": sample_shape[0] // 2,
                "upper_bound": upper_bound,
                "mask_indices_list": mask_indices_list,
            },
            dtypes=[model_dtype],
            col_names=["input_size", "output_size", "kernel_size", "num_params"],
            depth=4,
            verbose=0,
        )
        if training_utils.is_global_primary(args) is True:
            # Write to stderr, same as all the logs
            print(summary, file=sys.stderr)

    # Training logs
    training_log_path = training_utils.training_log_path(network_name, device, args.experiment)
    logger.info(f"Logging training run at {training_log_path}")
    summary_writer = SummaryWriter(training_log_path)

    signature = get_ssl_signature(input_shape=sample_shape)
    backbone_signature = get_signature(input_shape=sample_shape, num_outputs=0)
    file_handler: logging.Handler = logging.NullHandler()
    if training_utils.is_global_primary(args) is True:
        summary_writer.flush()
        fs_ops.write_config(network_name, net_for_info, signature=signature, rgb_stats=rgb_stats)
        file_handler = training_utils.setup_file_logging(training_log_path.joinpath("training.log"))
        training_utils.write_training_args_json(training_log_path, args)
        training_utils.write_training_data_json(training_log_path, {"training_samples": len(training_dataset)})

    moe_spec = None
    moe_expert_load_accumulator: Optional[training_utils.MoEExpertLoadAccumulator] = None
    if args.moe_training is True:
        moe_model = training_utils.unwrap_compiled_module(student_without_ddp).backbone
        moe_spec = get_moe_spec(moe_model)
        if moe_spec is None:
            raise cli.ValidationError("--moe-training requires a backbone with MoE support")

        if moe_spec.requires_expert_bias_update is True:
            moe_expert_load_accumulator = training_utils.MoEExpertLoadAccumulator()

            def update_moe_expert_biases(expert_loads: torch.Tensor) -> None:
                moe_model.update_moe_expert_biases(expert_loads)

    return_moe_training_output = moe_spec is not None and moe_spec.requires_training_output is True

    #
    # Training loop
    #
    track_extended_metrics = not args.no_extended_metrics
    if virtual_epoch_mode is True:
        # Continue the sampler stream from where the previous run stopped (per rank)
        train_sampler.set_start_sample((begin_epoch - 1) * epoch_num_batches * batch_size)
        train_iter = iter(training_loader)

    running_loss = training_utils.SmoothedValue()
    running_loss_dino_local = training_utils.SmoothedValue()
    running_loss_dino_global = training_utils.SmoothedValue()
    running_loss_koleo = training_utils.SmoothedValue()
    running_loss_ibot_patch = training_utils.SmoothedValue()
    running_moe_aux_loss: Optional[training_utils.SmoothedValue] = None
    if moe_spec is not None and moe_spec.has_auxiliary_loss is True:
        running_moe_aux_loss = training_utils.SmoothedValue(window_size=64)
    if track_extended_metrics is True:
        train_proto_agreement = training_utils.SmoothedValue()
        train_patch_agreement = training_utils.SmoothedValue()
        running_target_entropy = training_utils.SmoothedValue()
        running_dino_center_drift = training_utils.SmoothedValue()
        running_ibot_center_drift = training_utils.SmoothedValue()

    logger.info(f"Starting training with learning rate of {last_lr}")
    for epoch in range(begin_epoch, args.stop_epoch):
        tic = time.time()
        net.train()
        teacher.eval()

        # Clear metrics
        running_loss.clear()
        running_loss_dino_local.clear()
        running_loss_dino_global.clear()
        running_loss_koleo.clear()
        running_loss_ibot_patch.clear()
        if running_moe_aux_loss is not None:
            running_moe_aux_loss.clear()
        if track_extended_metrics is True:
            train_proto_agreement.clear()
            train_patch_agreement.clear()
            running_target_entropy.clear()
            running_dino_center_drift.clear()
            running_ibot_center_drift.clear()

        if args.sinkhorn_queue_size is not None or args.ibot_sinkhorn_queue_size is not None:
            queue_active = epoch > args.sinkhorn_queue_warmup_epochs
            dino_loss.set_queue_active(queue_active)
            ibot_patch_loss.set_queue_active(queue_active)
            logger.debug(f"Sinkhorn queue active: {queue_active}")

        if virtual_epoch_mode is False:
            train_sampler.set_epoch(epoch)

        epoch_first_step = (epoch - 1) * epoch_num_batches
        epoch_teacher_temp_schedule = torch.tensor(
            teacher_temp_schedule[epoch_first_step : epoch_first_step + epoch_num_batches],
            dtype=torch.float32,
            device=device,
        )
        logger.info(f"Epoch momentum: {momentum_schedule[epoch_first_step]}")
        logger.info(f"Epoch teacher temperature: {teacher_temp_schedule[epoch_first_step]}")
        if wd_schedule is not None:
            logger.info(f"Epoch wd: {wd_schedule[epoch_first_step]}")

        progress = tqdm(
            desc=f"Epoch {epoch}/{epochs-1}",
            total=epoch_samples,
            leave=False,
            disable=disable_tqdm,
            unit="samples",
            initial=0,
        )

        # Zero the parameter gradients
        optimizer.zero_grad()

        epoch_start = time.time()
        start_time = epoch_start
        last_idx = -1
        batch_iter: Iterator[tuple[int, Any]]
        if virtual_epoch_mode is True:
            batch_iter = ((i, next(train_iter)) for i in range(epoch_num_batches))
        else:
            batch_iter = enumerate(training_loader)

        for i, data in batch_iter:
            global_iter = ((epoch - 1) * epoch_num_batches) + i
            optimizer_update = (i == last_batch_idx) or ((i + 1) % grad_accum_steps == 0)
            sync_context = no_sync_cm if optimizer_update is False else nullcontext
            if i >= last_accum_start_idx:
                effective_accum_steps = last_accum_steps
            else:
                effective_accum_steps = grad_accum_steps

            teacher_temp = epoch_teacher_temp_schedule[i]
            if fsdp_mode is True and grad_accum_steps > 1:
                student.set_requires_gradient_sync(requires_gradient_sync=optimizer_update)
            if fsdp_mode is True and args.no_broadcast_buffers is False:
                fsdp_utils.broadcast_module_buffers(student)

            global_crops = data["collated_global_crops"].to(device, dtype=model_dtype, non_blocking=True)
            local_crops = data["collated_local_crops"].to(device, dtype=model_dtype, non_blocking=True)

            masks = data["collated_masks"].to(device, non_blocking=True)
            mask_indices_list = data["mask_indices_list"].to(device, non_blocking=True)
            n_masked_patches = mask_indices_list.size(0)
            upper_bound = data["upper_bound"]
            masks_weight = data["masks_weight"].to(device, non_blocking=True)

            n_local_crops_loss_terms = max(n_local_crops * n_global_crops, 1)
            n_global_crops_loss_terms = (n_global_crops - 1) * n_global_crops

            # Forward and backward
            with sync_context():
                with torch.amp.autocast(device.type, enabled=args.amp, dtype=amp_dtype):
                    with torch.no_grad():
                        # Teacher
                        teacher_embedding_after_head, teacher_masked_patch_tokens_after_head = teacher(
                            global_crops, n_global_crops, upper_bound, mask_indices_list
                        )
                        teacher_patch_tokens_raw = teacher_masked_patch_tokens_after_head
                        if args.centering == "centering":
                            # Track centers before update for drift computation
                            if track_extended_metrics is True:
                                prev_dino_center = dino_loss.center.clone()
                                prev_ibot_center = ibot_patch_loss.center.clone()

                            teacher_dino_softmax_centered = dino_loss.softmax_center_teacher(
                                teacher_embedding_after_head, teacher_temp=teacher_temp
                            ).view(n_global_crops, -1, *teacher_embedding_after_head.shape[1:])
                            dino_loss.update_center(teacher_embedding_after_head)

                            teacher_masked_patch_tokens_after_head = teacher_masked_patch_tokens_after_head.unsqueeze(0)
                            masked_teacher_ibot_softmax_centered = ibot_patch_loss.softmax_center_teacher(
                                teacher_masked_patch_tokens_after_head[:, :n_masked_patches], teacher_temp=teacher_temp
                            )
                            masked_teacher_ibot_softmax_centered = masked_teacher_ibot_softmax_centered.squeeze(0)
                            ibot_patch_loss.update_center(teacher_masked_patch_tokens_after_head[:, :n_masked_patches])

                        else:  # sinkhorn_knopp
                            teacher_dino_softmax_centered = dino_loss.sinkhorn_knopp_teacher(
                                teacher_embedding_after_head, teacher_temp=teacher_temp
                            ).view(n_global_crops, -1, *teacher_embedding_after_head.shape[1:])

                            masked_teacher_ibot_softmax_centered = ibot_patch_loss.sinkhorn_knopp_teacher(
                                teacher_masked_patch_tokens_after_head,
                                teacher_temp=teacher_temp,
                            )

                    # Student
                    student_output = student(
                        global_crops,
                        local_crops,
                        masks,
                        upper_bound,
                        mask_indices_list,
                        return_moe_training_output=return_moe_training_output,
                    )
                    student_global_embedding = student_output["global_embedding"]
                    student_global_embedding_after_head = student_output["global_embedding_after_head"]
                    student_local_embedding_after_head = student_output["local_embedding_after_head"]
                    student_global_masked_patch_tokens_after_head = student_output[
                        "global_masked_patch_tokens_after_head"
                    ]
                    if return_moe_training_output is True:
                        moe_training_output = student_output["moe_training_output"]
                        if moe_expert_load_accumulator is not None:
                            moe_expert_load_accumulator.add(moe_training_output["expert_loads"])
                        if moe_spec.has_auxiliary_loss is True:  # type: ignore[union-attr]
                            moe_aux_loss = moe_training_output["auxiliary_loss"]

                    # Local DINO loss
                    loss_dino_local_crops = dino_loss(
                        student_local_embedding_after_head.chunk(n_local_crops),
                        teacher_dino_softmax_centered.unbind(0),
                    ) / (n_global_crops_loss_terms + n_local_crops_loss_terms)
                    loss = args.dino_loss_weight * loss_dino_local_crops

                    # Global DINO loss
                    loss_scales = n_global_crops
                    loss_dino_global_crops = (
                        dino_loss(
                            [student_global_embedding_after_head],
                            [
                                teacher_dino_softmax_centered.flatten(0, 1)
                            ],  # These were chunked and stacked in reverse so A is matched to B
                        )
                        * loss_scales
                        / (n_global_crops_loss_terms + n_local_crops_loss_terms)
                    )
                    loss += args.dino_loss_weight * loss_dino_global_crops

                    # KoLeo loss
                    loss_koleo = sum(koleo_loss(p) for p in student_global_embedding.chunk(n_global_crops))
                    loss += args.koleo_loss_weight * loss_koleo

                    # iBOT loss
                    loss_ibot_patch = (
                        ibot_patch_loss(
                            student_global_masked_patch_tokens_after_head,
                            masked_teacher_ibot_softmax_centered,
                            student_masks_flat=masks,
                            masks_weight=masks_weight,
                            n_masked_patches=n_masked_patches,
                        )
                        * loss_scales
                        * ibot_loss_scale
                    )
                    loss += args.ibot_loss_weight * loss_ibot_patch

                ssl_loss = loss
                if moe_spec is not None and moe_spec.has_auxiliary_loss is True:
                    raw_loss = ssl_loss + moe_aux_loss  # pylint: disable=possibly-used-before-assignment
                else:
                    raw_loss = ssl_loss

                loss = raw_loss / effective_accum_steps
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if args.freeze_last_layer_epochs >= epoch:
                        student_without_ddp.dino_head.cancel_last_layer_gradients()
                        if student_without_ddp.ibot_head is not None:
                            student_without_ddp.ibot_head.cancel_last_layer_gradients()

                else:
                    loss.backward()
                    if args.freeze_last_layer_epochs >= epoch:
                        student_without_ddp.dino_head.cancel_last_layer_gradients()
                        if student_without_ddp.ibot_head is not None:
                            student_without_ddp.ibot_head.cancel_last_layer_gradients()

            if optimizer_update is True:
                if wd_schedule is not None:
                    wd = wd_schedule[global_iter]
                    training_utils.apply_wd_schedule(optimizer, wd)

                if scaler is not None:
                    if args.clip_grad_norm is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip_grad_norm)

                    scaler.step(optimizer)
                    scaler.update()
                else:
                    if args.clip_grad_norm is not None:
                        torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip_grad_norm)

                    optimizer.step()

                if moe_expert_load_accumulator is not None:
                    moe_expert_load_accumulator.flush(
                        update_moe_expert_biases  # pylint: disable=possibly-used-before-assignment
                    )

                optimizer.zero_grad()
                if step_update is True:
                    scheduler.step()

                # EMA update for the teacher
                training_utils.ema_update_(
                    list(teacher.parameters()),
                    list(student.parameters()),
                    momentum_schedule[global_iter],
                    stochastic_rounding=teacher_stochastic_rounding,
                    generator=teacher_ema_generator,
                )
                training_utils.ema_update_(
                    list(teacher.backbone.buffers()),
                    list(student_without_ddp.backbone.buffers()),
                    momentum_schedule[global_iter],
                    stochastic_rounding=teacher_stochastic_rounding,
                    generator=teacher_buffer_ema_generator,
                )

            # Statistics
            running_loss.update(ssl_loss.detach())
            running_loss_dino_local.update(loss_dino_local_crops.detach())
            running_loss_dino_global.update(loss_dino_global_crops.detach())
            running_loss_koleo.update(loss_koleo.detach())
            running_loss_ibot_patch.update(loss_ibot_patch.detach())
            if running_moe_aux_loss is not None:
                running_moe_aux_loss.update(moe_aux_loss.detach())

            if track_extended_metrics is True:
                probs_teacher = teacher_embedding_after_head.chunk(n_global_crops)
                probs_student = student_global_embedding_after_head.chunk(n_global_crops)
                pred_teacher = probs_teacher[0].argmax(dim=1)
                pred_student = probs_student[0].argmax(dim=1)
                train_proto_agreement.update(training_utils.accuracy(pred_teacher, pred_student))

                pred_patch_teacher = teacher_patch_tokens_raw.argmax(dim=1)
                pred_patch_student = student_global_masked_patch_tokens_after_head.argmax(dim=1)
                train_patch_agreement.update(training_utils.accuracy(pred_patch_teacher, pred_patch_student))

                with torch.no_grad():
                    p = teacher_dino_softmax_centered.detach()
                    p = p.reshape(-1, p.size(-1))  # (N, D)

                    # Mean distribution over prototypes (marginal)
                    m = p.mean(dim=0).clamp_min(1e-12)

                    # Entropy of the marginal
                    entropy = -(m * m.log()).sum()

                running_target_entropy.update(entropy.detach())

                # Compute center drift
                if args.centering == "centering":
                    dino_center_drift = torch.norm(dino_loss.center - prev_dino_center, p=2).detach()
                    ibot_center_drift = torch.norm(ibot_patch_loss.center - prev_ibot_center, p=2).detach()
                    running_dino_center_drift.update(dino_center_drift)
                    running_ibot_center_drift.update(ibot_center_drift)

            # Write statistics
            if (i + 1) % args.log_interval == 0 or i == last_batch_idx:
                time_now = time.time()
                time_cost = time_now - start_time
                iters_processed_in_interval = i - last_idx
                rate = iters_processed_in_interval * (batch_size * args.world_size) / time_cost

                avg_time_per_iter = time_cost / iters_processed_in_interval
                remaining_iters_in_epoch = last_batch_idx - i
                estimated_time_to_finish_epoch = remaining_iters_in_epoch * avg_time_per_iter

                start_time = time_now
                last_idx = i
                cur_lr = float(max(scheduler.get_last_lr()))

                running_loss.synchronize_between_processes(device)
                running_loss_dino_local.synchronize_between_processes(device)
                running_loss_dino_global.synchronize_between_processes(device)
                running_loss_koleo.synchronize_between_processes(device)
                running_loss_ibot_patch.synchronize_between_processes(device)
                if running_moe_aux_loss is not None:
                    running_moe_aux_loss.synchronize_between_processes(device)
                if track_extended_metrics is True:
                    train_proto_agreement.synchronize_between_processes(device)
                    train_patch_agreement.synchronize_between_processes(device)
                    running_target_entropy.synchronize_between_processes(device)
                    if args.centering == "centering":
                        running_dino_center_drift.synchronize_between_processes(device)
                        running_ibot_center_drift.synchronize_between_processes(device)

                with training_utils.single_handler_logging(logger, file_handler, enabled=not disable_tqdm) as log:
                    log.info(
                        f"[Trn] Epoch {epoch}/{epochs-1}, iter {i+1}/{last_batch_idx+1}  "
                        f"Loss: {running_loss.avg:.4f}  "
                        f"Elapsed: {format_duration(time_now-epoch_start)}  "
                        f"ETA: {format_duration(estimated_time_to_finish_epoch)}  "
                        f"T: {time_cost:.1f}s  "
                        f"R: {rate:.1f} samples/s  "
                        f"LR: {cur_lr:.4e}"
                    )
                    if running_moe_aux_loss is not None:
                        log.info(
                            f"[Trn] Epoch {epoch}/{epochs-1}, iter {i+1}/{last_batch_idx+1}  "
                            f"MoE auxiliary loss: {running_moe_aux_loss.avg:.4f}"
                        )

                if training_utils.is_global_primary(args) is True:
                    summary_writer.add_scalars(
                        "loss",
                        {
                            "training": running_loss.avg,
                            "local": running_loss_dino_local.avg,
                            "global": running_loss_dino_global.avg,
                            "koleo": running_loss_koleo.avg,
                            "patch": running_loss_ibot_patch.avg,
                        },
                        ((epoch - 1) * epoch_samples) + ((i + 1) * batch_size * args.world_size),
                    )
                    if running_moe_aux_loss is not None:
                        summary_writer.add_scalars(
                            "loss",
                            {"moe_auxiliary": running_moe_aux_loss.avg},
                            ((epoch - 1) * epoch_samples) + ((i + 1) * batch_size * args.world_size),
                        )
                    if track_extended_metrics is True:
                        metrics = {
                            "prototype_agreement": train_proto_agreement.avg,
                            "patch_agreement": train_patch_agreement.avg,
                            "target_entropy": running_target_entropy.avg,
                        }
                        if args.centering == "centering":
                            metrics["dino_center_drift"] = running_dino_center_drift.avg
                            metrics["ibot_center_drift"] = running_ibot_center_drift.avg

                        summary_writer.add_scalars(
                            "performance",
                            metrics,
                            ((epoch - 1) * epoch_samples) + ((i + 1) * batch_size * args.world_size),
                        )

            # Update progress bar
            progress.update(n=batch_size * args.world_size)

        progress.close()

        # Epoch training metrics
        logger.info(f"[Trn] Epoch {epoch}/{epochs-1} training_loss: {running_loss.global_avg:.4f}")
        logger.info(f"[Trn] Epoch {epoch}/{epochs-1} dino_local_loss: {running_loss_dino_local.global_avg:.4f}")
        logger.info(f"[Trn] Epoch {epoch}/{epochs-1} dino_global_loss: {running_loss_dino_global.global_avg:.4f}")
        logger.info(f"[Trn] Epoch {epoch}/{epochs-1} koleo_loss: {running_loss_koleo.global_avg:.4f}")
        logger.info(f"[Trn] Epoch {epoch}/{epochs-1} ibot_patch_loss: {running_loss_ibot_patch.global_avg:.4f}")
        if running_moe_aux_loss is not None:
            logger.info(
                f"[Trn] Epoch {epoch}/{epochs-1} training_moe_auxiliary_loss: {running_moe_aux_loss.global_avg:.4f}"
            )
        if track_extended_metrics is True:
            logger.info(f"[Trn] Epoch {epoch}/{epochs-1} prototype_agreement: {train_proto_agreement.global_avg:.4f}")
            logger.info(f"[Trn] Epoch {epoch}/{epochs-1} patch_agreement: {train_patch_agreement.global_avg:.4f}")
            logger.info(f"[Trn] Epoch {epoch}/{epochs-1} target_entropy: {running_target_entropy.global_avg:.4f}")
            if args.centering == "centering":
                logger.info(
                    f"[Trn] Epoch {epoch}/{epochs-1} dino_center_drift: {running_dino_center_drift.global_avg:.4f}"
                )
                logger.info(
                    f"[Trn] Epoch {epoch}/{epochs-1} ibot_center_drift: {running_ibot_center_drift.global_avg:.4f}"
                )

        # Learning rate scheduler update
        if step_update is False:
            scheduler.step()
        if last_lr != float(max(scheduler.get_last_lr())):
            last_lr = float(max(scheduler.get_last_lr()))
            logger.info(f"Updated learning rate to: {last_lr}")

        # Checkpoint model
        if epoch % args.save_frequency == 0:
            if fsdp_mode is True:
                student_state = fsdp_utils.gather_full_model_state_dict(model_to_save["student"])
                teacher_state = fsdp_utils.gather_full_model_state_dict(model_to_save["teacher"])
                full_model_state = {
                    **{f"student.{k}": v for k, v in student_state.items()},
                    **{f"teacher.{k}": v for k, v in teacher_state.items()},
                    **{f"dino_loss.{k}": v for k, v in model_to_save["dino_loss"].state_dict().items()},
                    **{f"koleo_loss.{k}": v for k, v in model_to_save["koleo_loss"].state_dict().items()},
                    **{f"ibot_patch_loss.{k}": v for k, v in model_to_save["ibot_patch_loss"].state_dict().items()},
                }
                backbone_model_state = fsdp_utils.extract_submodule_state_dict(
                    teacher_state, model_to_save["teacher"], model_to_save["teacher"].backbone
                )
            else:
                full_model_state = None
                backbone_model_state = None

            training_utils.save_training_checkpoint(
                args,
                network_name,
                epoch,
                model_to_save,
                signature,
                {},
                rgb_stats,
                optimizer,
                scheduler,
                scaler,
                None,
                fsdp_mode=fsdp_mode,
                fsdp_model_state=full_model_state,
            )
            training_utils.save_training_checkpoint(
                args,
                backbone_name,
                epoch,
                model_to_save["teacher"].backbone,
                backbone_signature,
                {},
                rgb_stats,
                optimizer=None,
                scheduler=None,
                scaler=None,
                model_base=None,
                fsdp_mode=fsdp_mode,
                fsdp_model_state=backbone_model_state,
            )
            if args.keep_last is not None and training_utils.is_global_primary(args) is True:
                fs_ops.clean_checkpoints(network_name, args.keep_last)
                fs_ops.clean_checkpoints(backbone_name, args.keep_last)

        # Epoch timing
        toc = time.time()
        logger.info(f"Total time: {format_duration(toc - tic)}")
        logger.info("---")

    summary_writer.close()

    # Checkpoint model
    if fsdp_mode is True:
        student_state = fsdp_utils.gather_full_model_state_dict(model_to_save["student"])
        teacher_state = fsdp_utils.gather_full_model_state_dict(model_to_save["teacher"])
        full_model_state = {
            **{f"student.{k}": v for k, v in student_state.items()},
            **{f"teacher.{k}": v for k, v in teacher_state.items()},
            **{f"dino_loss.{k}": v for k, v in model_to_save["dino_loss"].state_dict().items()},
            **{f"koleo_loss.{k}": v for k, v in model_to_save["koleo_loss"].state_dict().items()},
            **{f"ibot_patch_loss.{k}": v for k, v in model_to_save["ibot_patch_loss"].state_dict().items()},
        }
        backbone_model_state = fsdp_utils.extract_submodule_state_dict(
            teacher_state, model_to_save["teacher"], model_to_save["teacher"].backbone
        )
    else:
        full_model_state = None
        backbone_model_state = None

    training_utils.save_training_checkpoint(
        args,
        network_name,
        epoch,
        model_to_save,
        signature,
        {},
        rgb_stats,
        optimizer,
        scheduler,
        scaler,
        None,
        fsdp_mode=fsdp_mode,
        fsdp_model_state=full_model_state,
    )
    training_utils.save_training_checkpoint(
        args,
        backbone_name,
        epoch,
        model_to_save["teacher"].backbone,
        backbone_signature,
        {},
        rgb_stats,
        optimizer=None,
        scheduler=None,
        scaler=None,
        model_base=None,
        fsdp_mode=fsdp_mode,
        fsdp_model_state=backbone_model_state,
    )

    training_utils.shutdown_distributed_mode(args)


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Pretrain model",
        epilog=(
            "Usage examples\n"
            "==============\n"
            "torchrun --nproc_per_node=2 -m birder.scripts.train_dino_v2 \\\n"
            "    --network vit_b14 \\\n"
            "    --ibot-separate-head \\\n"
            "    --local-crop-size 98 98 \\\n"
            "    --centering sinkhorn_knopp \\\n"
            "    --opt adamw \\\n"
            "    --lr 0.0002 \\\n"
            "    --lr-scheduler cosine \\\n"
            "    --lr-cosine-min 1e-6 \\\n"
            "    --epochs 100 \\\n"
            "    --warmup-epochs 10 \\\n"
            "    --batch-size 32 \\\n"
            "    --wd 0.04 \\\n"
            "    --wd-end 0.2 \\\n"
            "    --norm-wd 0 \\\n"
            "    --clip-grad-norm 3 \\\n"
            "    --amp --amp-dtype bfloat16 \\\n"
            "    --compile \\\n"
            "    --data-path data/training data/raw_data\n"
        ),
        formatter_class=cli.ArgumentHelpFormatter,
    )
    parser.add_argument("-n", "--network", type=str, help="the neural network to use")
    parser.add_argument("-t", "--tag", type=str, help="add model tag")
    parser.add_argument(
        "--model-config",
        action=cli.FlexibleDictAction,
        help=(
            "override the model default configuration, accepts key-value pairs or JSON "
            "('drop_path_rate=0.2' or '{\"units\": [3, 24, 36, 3], \"dropout\": 0.2}'"
        ),
    )
    parser.add_argument("--dino-loss-weight", type=float, default=1.0, help="weight for the DINO loss component")
    parser.add_argument("--dino-out-dim", type=int, default=65536, help="dimensionality of the DINO head output")
    parser.add_argument("--dino-head-layers", type=int, default=3, help="number of DINO head layers")
    parser.add_argument("--dino-head-hidden-dim", type=int, default=2048, help="DINO head hidden dimensionality")
    parser.add_argument("--head-bottleneck-dim", type=int, default=256, help="dimensionality of heads output")
    parser.add_argument("--koleo-loss-weight", type=float, default=0.1, help="weight for the KoLeo regularization loss")
    parser.add_argument("--ibot-loss-weight", type=float, default=1.0, help="weight for the iBOT loss component")
    parser.add_argument(
        "--ibot-mask-probability", type=float, default=0.5, help="probability of applying masking for iBOT training"
    )
    parser.add_argument(
        "--ibot-separate-head", default=False, action="store_true", help="use separate head for iBOT loss computation"
    )
    parser.add_argument("--ibot-out-dim", type=int, default=65536, help="dimensionality of the iBOT head output")
    parser.add_argument(
        "--image-embedding-norm",
        default=False,
        action="store_true",
        help="apply LayerNorm to image embeddings before the DINO head and KoLeo loss",
    )
    parser.add_argument(
        "--momentum-teacher",
        type=float,
        default=0.992,
        help="base EMA parameter for teacher update, set a higher value with small batches",
    )
    parser.add_argument(
        "--no-teacher-stochastic-rounding",
        default=False,
        action="store_true",
        help="disable stochastic rounding of bfloat16 teacher EMA updates (updates below bfloat16 resolution are lost)",
    )
    parser.add_argument(
        "--warmup-teacher-temp",
        type=float,
        default=0.04,
        help="initial value for the teacher temperature, try decreasing it if the training loss does not decrease",
    )
    parser.add_argument(
        "--teacher-temp", type=float, default=0.07, help="final value (after linear warmup) of the teacher temperature"
    )
    parser.add_argument(
        "--warmup-teacher-temp-epochs", type=int, default=30, help="number of warmup epochs for the teacher temperature"
    )
    parser.add_argument(
        "--freeze-last-layer-epochs",
        default=1,
        type=int,
        help=(
            "number of epochs during which the output layer is frozen, "
            "try increasing this value if the loss does not decrease"
        ),
    )
    parser.add_argument("--local-crops-number", type=int, default=8, help="number of small local views to generate")
    parser.add_argument(
        "--local-crop-size", type=int, nargs="+", default=[96, 96], metavar=("H", "W"), help="local view size"
    )
    parser.add_argument(
        "--centering",
        type=str,
        choices=["centering", "sinkhorn_knopp"],
        default="centering",
        help="algorithm for centering",
    )
    parser.add_argument(
        "--sinkhorn-queue-size", type=int, help="per-process queue size (in samples) for the DINO Sinkhorn target"
    )
    parser.add_argument(
        "--ibot-sinkhorn-queue-size",
        type=int,
        help="per-process queue size (in masked patches) for the iBOT Sinkhorn target",
    )
    parser.add_argument(
        "--sinkhorn-queue-warmup-epochs",
        type=int,
        default=0,
        help="number of initial epochs to disable Sinkhorn queueing",
    )
    parser.add_argument(
        "--no-extended-metrics",
        default=False,
        action="store_true",
        help="disable extended metrics (prototype/patch agreement, target entropy, center drift)",
    )
    parser.add_argument("--adapt-size", type=int, nargs="+", metavar=("H", "W"), help="resize after loading")
    parser.add_argument(
        "--moe-training",
        default=False,
        action="store_true",
        help="enable MoE training behavior, including auxiliary balancing losses and expert-bias updates",
    )
    training_cli.add_optimization_args(parser)
    training_cli.add_lr_wd_args(parser, wd_end=True, backbone_layer_decay=True)
    training_cli.add_lr_scheduler_args(parser)
    training_cli.add_training_schedule_args(parser, default_epochs=200)
    training_cli.add_batch_norm_args(parser)
    training_cli.add_input_args(parser)
    training_cli.add_data_aug_args(parser, default_level=5, default_min_scale=0.35, default_re_prob=0.0)
    training_cli.add_dataloader_args(parser, default_drop_last=True)
    training_cli.add_precision_args(parser)
    training_cli.add_grad_checkpointing_args(parser)
    training_cli.add_compile_args(parser, teacher=True)
    training_cli.add_checkpoint_args(parser)
    training_cli.add_distributed_args(parser, fsdp=True)
    training_cli.add_logging_and_debug_args(parser, default_log_interval=100)
    training_cli.add_training_data_args(parser, unsupervised=True, wds_extra_shuffle=False)

    return parser


def validate_args(args: argparse.Namespace) -> None:
    args.data_path = [str(p) for p in args.data_path]
    args.size = cli.parse_size(args.size)
    args.adapt_size = cli.parse_size(args.adapt_size)
    args.local_crop_size = cli.parse_size(args.local_crop_size)

    # This will capture the common argument mistakes
    training_cli.common_args_validation(args)

    # Script specific checks
    if registry.exists(args.network, task=Task.IMAGE_CLASSIFICATION, net_type=MaskedTokenRetentionMixin) is False:
        raise cli.ValidationError(f"--network {args.network} not supported, see list-models tool for available options")
    if args.layer_decay is not None:
        raise cli.ValidationError(
            "--layer-decay cannot be used with the composite DINO v2 model, use --backbone-layer-decay"
        )
    if args.centering != "sinkhorn_knopp" and (
        args.sinkhorn_queue_size is not None or args.ibot_sinkhorn_queue_size is not None
    ):
        raise cli.ValidationError(
            "--sinkhorn-queue-size and --ibot-sinkhorn-queue-size require --centering sinkhorn_knopp"
        )
    if args.moe_training is True:
        if args.batch_size % 8 != 0:
            raise cli.ValidationError("--moe-training requires local --batch-size to be divisible by 8")
        if args.drop_last is False:
            raise cli.ValidationError("--moe-training cannot be used with --no-drop-last")


def args_from_dict(**kwargs: Any) -> argparse.Namespace:
    parser = get_args_parser()
    parser.set_defaults(**kwargs)
    args = parser.parse_args([])
    validate_args(args)

    return args


def main(overrides: Optional[TrainOverrides] = None) -> None:
    parser = get_args_parser()
    args = parser.parse_args()
    validate_args(args)

    if settings.MODELS_DIR.exists() is False:
        logger.info(f"Creating {settings.MODELS_DIR} directory...")
        settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if args.wds_cache_dir is not None and Path(args.wds_cache_dir).exists() is False:
        logger.info(f"Creating {args.wds_cache_dir} directory...")
        Path(args.wds_cache_dir).mkdir(parents=True, exist_ok=True)

    train(args, overrides=overrides)


if __name__ == "__main__":
    logger = logging.getLogger(getattr(__spec__, "name", __name__))
    main()
