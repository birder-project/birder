"""
Knowledge Distillation training script.
Supports:
 * Logits matching (Soft distillation), https://arxiv.org/abs/1503.02531
 * Hard-label distillation, https://arxiv.org/pdf/2012.12877
 * Distillation token, https://arxiv.org/pdf/2012.12877
 * Embedding matching (L2-normalized MSE)
"""

import argparse
import logging
import math
import sys
import time
import typing
from collections.abc import Callable
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any
from typing import Literal
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.amp
import torch.nn.functional as F
import torchinfo
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.datasets import FakeData
from torchvision.datasets import ImageFolder
from tqdm import tqdm

from birder.common import cli
from birder.common import fs_ops
from birder.common import lib
from birder.common import training_cli
from birder.common import training_utils
from birder.common.lib import format_duration
from birder.common.lib import get_network_name
from birder.conf import settings
from birder.data.collators.classification import MixupCutmixCollator
from birder.data.collators.naflex import NaFlexBatchProcessor
from birder.data.collators.naflex import NaFlexMixupTrainingCollator
from birder.data.collators.naflex import NaFlexTrainingCollator
from birder.data.collators.naflex import resolve_naflex_batch_specs
from birder.data.dataloader.webdataset import make_wds_loader
from birder.data.datasets.directory import HierarchicalImageFolder
from birder.data.datasets.directory import get_image_loader
from birder.data.datasets.naflex import NaFlexMultiScaleDataset
from birder.data.datasets.webdataset import WDSImageDecoder
from birder.data.datasets.webdataset import get_wds_num_shards
from birder.data.datasets.webdataset import make_wds_dataset
from birder.data.datasets.webdataset import prepare_wds_args
from birder.data.datasets.webdataset import wds_args_from_info
from birder.data.transforms.classification import get_mixup_cutmix
from birder.data.transforms.classification import get_rgb_stats
from birder.data.transforms.classification import inference_preset
from birder.data.transforms.naflex import inference_preset as naflex_inference_preset
from birder.model_registry import Task
from birder.model_registry import registry
from birder.net.base import DetectorBackbone
from birder.net.base import get_moe_spec
from birder.net.base import get_signature

logger = logging.getLogger(__name__)

DistType = Literal["soft", "hard", "deit", "embedding"]
ImageLoader = Callable[[str], Any]
ImageTransform = Callable[[Any], torch.Tensor]
TransformFactory = Callable[[argparse.Namespace], ImageTransform]


@dataclass(frozen=True)
class TrainOverrides:
    training_transform: Optional[TransformFactory] = None
    validation_transform: Optional[TransformFactory] = None
    image_loader: Optional[ImageLoader] = None
    wds_image_decoder: Optional[WDSImageDecoder] = None


class EmbeddingDistillWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        x: torch.Tensor,
        grid_sizes: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        return_moe_training_output: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[tuple[torch.Tensor, torch.Tensor], dict[str, torch.Tensor]]:
        if return_moe_training_output is True:
            if grid_sizes is None:
                features, moe_training_output = self.model.forward_features(x, return_moe_training_output=True)
                embedding = self.model.embedding_from_features(features)
            else:
                features, moe_training_output = self.model.forward_features(
                    x,
                    grid_sizes=grid_sizes,
                    valid_mask=valid_mask,
                    return_moe_training_output=True,
                )
                embedding = self.model.embedding_from_features(features, valid_mask)
        elif grid_sizes is None:
            embedding = self.model.embedding(x)
        else:
            embedding = self.model.embedding(x, grid_sizes=grid_sizes, valid_mask=valid_mask)

        outputs = self.model.classify(embedding)
        if return_moe_training_output is True:
            return ((outputs, embedding), moe_training_output)

        return (outputs, embedding)


def train(args: argparse.Namespace, overrides: Optional[TrainOverrides] = None) -> None:
    if overrides is None:
        overrides = TrainOverrides()

    #
    # Initialize
    #
    device, device_id, disable_tqdm = training_utils.init_training(args, logger)

    if args.type != "soft":
        args.temperature = 1.0

    teacher, (class_to_idx, signature, teacher_rgb_stats, *_) = fs_ops.load_model(
        device,
        args.teacher,
        config=args.teacher_model_config,
        tag=args.teacher_tag,
        epoch=args.teacher_epoch,
        new_size=args.size,
        inference=True,
        pts=args.pts,
        pt2=args.pt2,
    )
    if args.size is None:
        args.size = lib.get_size_from_signature(signature)

    logger.info(f"Using size={args.size}")

    num_outputs = len(class_to_idx)
    batch_size: int = args.batch_size
    grad_accum_steps: int = args.grad_accum_steps
    model_ema_steps: int = args.model_ema_steps
    logger.debug(f"Effective batch size = {batch_size * grad_accum_steps * args.world_size}")

    #
    # Data
    #
    rgb_stats = get_rgb_stats(args.rgb_mode, args.rgb_mean, args.rgb_std)
    if rgb_stats != teacher_rgb_stats:
        logger.warning(f"Training RGB stats {rgb_stats}, but teacher was saved with {teacher_rgb_stats}")

    collate_fn: Optional[Callable[[Any], Any]] = None
    validation_collate_fn: Optional[Callable[[Any], Any]] = None
    naflex_batch_processor: Optional[NaFlexBatchProcessor] = None
    wds_num_shards: Optional[int] = None
    if args.naflex is True:
        patch_size = teacher.stem_stride
        validation_max_seq_len = resolve_naflex_batch_specs(args.size, patch_size)[0].max_seq_len
        naflex_specs = resolve_naflex_batch_specs(args.size, patch_size, args.naflex_sizes, args.naflex_patch_sizes)
    else:
        naflex_specs = ()

    if len(set(naflex_specs)) > 1:
        if overrides.training_transform is not None:
            raise ValueError("NaFlex batch scheduling does not support a custom training transform")

        naflex_transforms = {spec: training_utils.get_naflex_training_transform(args, spec) for spec in naflex_specs}
        logger.debug(f"Using NaFlex batch specifications: {list(naflex_specs)}")

        training_transform = None
        if args.mixup_alpha is None:
            naflex_collator = NaFlexTrainingCollator()
        else:
            logger.debug("NaFlex Mixup collate activated")
            naflex_collator = NaFlexMixupTrainingCollator(
                patch_size=None, num_classes=num_outputs, alpha=args.mixup_alpha, p=args.mixup_cutmix_prob
            )

        naflex_batch_processor = NaFlexBatchProcessor(
            naflex_collator, naflex_specs, naflex_transforms, seed=args.seed or 0
        )

    elif overrides.training_transform is not None:
        training_transform = overrides.training_transform(args)
    elif args.naflex is True:
        spec = naflex_specs[0]
        training_transform = training_utils.get_naflex_training_transform(args, spec)
    else:
        training_transform = training_utils.get_training_transform(args)

    if overrides.validation_transform is not None:
        val_transform = overrides.validation_transform(args)
    elif args.naflex is True:
        val_transform = naflex_inference_preset(patch_size, validation_max_seq_len, rgb_stats)
    else:
        val_transform = inference_preset(args.size, rgb_stats, 1.0)

    if args.naflex is True:
        validation_collate_fn = NaFlexTrainingCollator(patch_size)
        if naflex_batch_processor is None:
            spec = naflex_specs[0]
            if args.mixup_alpha is not None:
                logger.debug("NaFlex Mixup collate activated")
                collate_fn = NaFlexMixupTrainingCollator(
                    patch_size=spec.patch_size,
                    num_classes=num_outputs,
                    alpha=args.mixup_alpha,
                    p=args.mixup_cutmix_prob,
                )
            else:
                collate_fn = NaFlexTrainingCollator(spec.patch_size)

    elif args.mixup_alpha is not None or args.cutmix is True:
        logger.debug("Mixup / cutmix collate activated")
        mixup_cutmix = get_mixup_cutmix(args.mixup_alpha, num_outputs, args.cutmix, prob=args.mixup_cutmix_prob)
        collate_fn = MixupCutmixCollator(mixup_cutmix)

    if args.use_fake_data is True:
        logger.warning("Using fake data")
        training_dataset = FakeData(
            10000, (args.channels, *args.size), num_classes=num_outputs, transform=training_transform
        )
        validation_dataset = FakeData(
            1000, (args.channels, *args.size), num_classes=num_outputs, transform=val_transform, random_offset=10000
        )

    elif args.wds is True:
        if overrides.wds_image_decoder is not None:
            wds_image_decoder = overrides.wds_image_decoder
        else:
            wds_image_decoder = args.img_loader

        training_wds_path: str | list[str]
        val_wds_path: str | list[str]
        if args.wds_info is not None:
            training_wds_path, training_size = wds_args_from_info(args.wds_info, args.wds_training_split)
            val_wds_path, val_size = wds_args_from_info(args.wds_info, args.wds_val_split)
            if args.wds_train_size is not None:
                training_size = args.wds_train_size
            if args.wds_val_size is not None:
                val_size = args.wds_val_size
        else:
            training_wds_path, training_size = prepare_wds_args(args.data_path, args.wds_train_size, device)
            val_wds_path, val_size = prepare_wds_args(args.val_path, args.wds_val_size, device)

        training_dataset = make_wds_dataset(
            training_wds_path,
            dataset_size=training_size,
            shuffle=True,
            samples_names=False,
            transform=training_transform,
            image_decoder=wds_image_decoder,
            channels=args.channels,
            cache_dir=args.wds_cache_dir,
        )
        validation_dataset = make_wds_dataset(
            val_wds_path,
            dataset_size=val_size,
            shuffle=False,
            samples_names=False,
            transform=val_transform,
            image_decoder=wds_image_decoder,
            channels=args.channels,
            cache_dir=args.wds_cache_dir,
        )

        ds_class_to_idx = fs_ops.read_class_file(args.wds_class_file)
        assert class_to_idx == ds_class_to_idx
        if naflex_batch_processor is not None:
            wds_num_shards = get_wds_num_shards(training_dataset)

    else:
        if args.hierarchical is True:
            dataset_cls = HierarchicalImageFolder
        else:
            dataset_cls = ImageFolder

        if overrides.image_loader is not None:
            image_loader = overrides.image_loader
        else:
            image_loader = get_image_loader(args.img_loader, args.channels)

        training_dataset = dataset_cls(
            args.data_path,
            transform=training_transform,
            loader=image_loader,
            allow_empty=args.allow_empty,
        )
        validation_dataset = dataset_cls(
            args.val_path,
            transform=val_transform,
            loader=image_loader,
            allow_empty=True,
        )
        assert training_dataset.class_to_idx == validation_dataset.class_to_idx
        ds_class_to_idx = training_dataset.class_to_idx
        assert class_to_idx == ds_class_to_idx

    if args.wds is False and naflex_batch_processor is not None:
        training_dataset = NaFlexMultiScaleDataset(training_dataset, naflex_batch_processor)
        collate_fn = naflex_batch_processor.base_collator

    logger.info(f"Using device {device}:{device_id}")
    logger.info(f"Training dataset has {len(training_dataset):,} samples")
    logger.info(f"Validation dataset has {len(validation_dataset):,} samples")

    # Data loaders and samplers
    virtual_epoch_mode = args.steps_per_epoch is not None
    train_sampler, validation_sampler = training_utils.get_samplers(
        args, training_dataset, validation_dataset, device=device, infinite=virtual_epoch_mode
    )

    if args.wds is True:
        wds_batcher: Optional[Callable[..., Iterator[tuple[Any, ...]]]] = None
        if naflex_batch_processor is not None:
            wds_batcher = partial(
                naflex_batch_processor.iter_batches,
                batch_size=batch_size,
                drop_last=args.drop_last,
            )

        training_loader = make_wds_loader(
            training_dataset,
            batch_size,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            collate_fn=None if naflex_batch_processor is not None else collate_fn,
            world_size=args.world_size,
            pin_memory=args.pin_memory,
            drop_last=args.drop_last,
            persistent_workers=args.persistent_workers,
            shuffle=args.wds_extra_shuffle,
            infinite=virtual_epoch_mode,
            batcher=wds_batcher,
            num_shards=wds_num_shards,
        )

        validation_loader = make_wds_loader(
            validation_dataset,
            batch_size,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            collate_fn=validation_collate_fn,
            world_size=args.world_size,
            pin_memory=args.pin_memory,
            persistent_workers=args.persistent_workers,
            exact=True,
        )

    else:
        training_loader = DataLoader(
            training_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            collate_fn=collate_fn,
            pin_memory=args.pin_memory,
            drop_last=args.drop_last,
            persistent_workers=args.persistent_workers,
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=batch_size,
            sampler=validation_sampler,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            collate_fn=validation_collate_fn,
            pin_memory=args.pin_memory,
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

    assert args.model_ema is False or model_ema_steps <= optimizer_steps_per_epoch

    last_batch_idx = epoch_num_batches - 1
    last_accum_steps = epoch_num_batches % grad_accum_steps
    if last_accum_steps == 0:
        last_accum_steps = grad_accum_steps

    last_accum_start_idx = epoch_num_batches - last_accum_steps
    begin_epoch = 1 if args.resume_epoch is None else args.resume_epoch + 1
    epochs = args.epochs + 1
    args.stop_epoch = training_utils.normalize_stop_epoch(epochs, args.stop_epoch)

    logger.debug(
        f"Epoch has {epoch_num_batches} iterations ({optimizer_steps_per_epoch} steps), "
        f"virtual mode={virtual_epoch_mode}"
    )
    training_epochs = max(0, args.stop_epoch - begin_epoch)

    # Approximate total: does not account for --drop-last or sampler padding
    logger.info(f"Training will process {epoch_samples * training_epochs:,} samples over {training_epochs} epochs")

    #
    # Initialize networks
    #
    model_dtype: torch.dtype = getattr(torch, args.model_dtype)
    sample_shape = (batch_size, args.channels, *args.size)  # B, C, H, W
    student_name = get_network_name(args.student, tag=args.student_tag)

    if args.resume_epoch is not None:
        student, class_to_idx_saved, checkpoint_rgb_stats, training_states = fs_ops.load_checkpoint(
            device,
            args.student,
            config=args.student_model_config,
            tag=args.student_tag,
            epoch=args.resume_epoch,
            new_size=args.size,
            strict=not args.non_strict_weights,
        )
        if checkpoint_rgb_stats != rgb_stats:
            logger.warning(
                f"Resuming training with RGB stats {rgb_stats}, "
                f"but checkpoint was saved with {checkpoint_rgb_stats}"
            )
        assert class_to_idx == class_to_idx_saved

    else:
        student = registry.net_factory(
            args.student,
            num_outputs,
            sample_shape[1],
            config=args.student_model_config,
            size=args.size,
        )
        training_states = fs_ops.TrainingStates.empty()

    if args.naflex is True:
        if student.stem_stride != teacher.stem_stride:
            raise RuntimeError(
                f"NaFlex KD requires student and teacher token grids to match, got student stride "
                f"{student.stem_stride} and teacher stride {teacher.stem_stride}"
            )
        if args.naflex_patch_sizes is not None:
            student.set_naflex_patch_resampling()
            teacher.set_naflex_patch_resampling()

    teacher.to(device, dtype=model_dtype)
    student.to(device, dtype=model_dtype)
    if args.channels_last is True:
        teacher = teacher.to(memory_format=torch.channels_last)
        student = student.to(memory_format=torch.channels_last)
        logger.debug("Using channels-last memory format")

    if args.freeze_body is True:
        student.freeze(freeze_classifier=False, unfreeze_features=args.unfreeze_features)
    elif args.freeze_stages is not None:
        student.freeze_stages(up_to_stage=args.freeze_stages)
    elif args.freeze_layers is not None:
        frozen_layers = training_utils.freeze_layers_by_block_group_regex(student, args.freeze_layers)
        logger.info(f"Froze {frozen_layers} layers using block_group_regex")

    if args.freeze_modules is not None:
        training_utils.freeze_modules_by_name(student, args.freeze_modules)
        logger.info(f"Froze modules: {', '.join(args.freeze_modules)}")

    if args.freeze_bn is True:
        student = training_utils.freeze_batchnorm2d(student)
    elif args.sync_bn is True and args.distributed is True:
        student = torch.nn.SyncBatchNorm.convert_sync_batchnorm(student)

    if args.fast_matmul is True or args.amp is True:
        torch.set_float32_matmul_precision("high")

    if args.grad_checkpointing is True:
        student.set_grad_checkpointing(
            segments=args.grad_checkpointing_segments,
            preserve_rng_state=args.grad_checkpointing_preserve_rng_state,
        )

    distillation_type: DistType = args.type
    embedding_projection: Optional[torch.nn.Module] = None
    if distillation_type == "embedding":
        if student.embedding_size == teacher.embedding_size:
            embedding_projection = torch.nn.Identity()
        else:
            logger.info(
                f"Creating embedding projection layer from {student.embedding_size} to {teacher.embedding_size}"
            )
            embedding_projection = torch.nn.Linear(student.embedding_size, teacher.embedding_size)

        embedding_projection.to(device, dtype=model_dtype)
        projection_state = None
        if training_states.extra_states is not None:
            projection_state = training_states.extra_states.get("embedding_projection")

        if projection_state is not None:
            embedding_projection.load_state_dict(projection_state)
        elif args.resume_epoch is not None and student.embedding_size != teacher.embedding_size:
            logger.warning(
                "No embedding projection found in the checkpoint states, starting from a new random projection"
            )

    #
    # Loss criteria, optimizer, learning rate scheduler and training parameter groups
    #

    # Learning rate scaling
    lr = training_utils.scale_lr(args)

    # Training parameter groups and loss criteria
    custom_keys_weight_decay = training_utils.get_wd_custom_keys(args)
    parameters = training_utils.optimizer_parameter_groups(
        student,
        args.wd,
        base_lr=lr,
        norm_weight_decay=args.norm_wd,
        custom_keys_weight_decay=custom_keys_weight_decay,
        custom_layer_weight_decay=args.custom_layer_wd,
        layer_decay=args.layer_decay,
        layer_decay_min_scale=args.layer_decay_min_scale,
        layer_decay_no_opt_scale=args.layer_decay_no_opt_scale,
        bias_lr=training_utils.scale_optional_lr(args, args.bias_lr),
        custom_layer_lr_scale=args.custom_layer_lr_scale,
    )
    if embedding_projection is not None:
        projection_parameters = training_utils.optimizer_parameter_groups(
            embedding_projection,
            args.wd,
            base_lr=lr,
            norm_weight_decay=args.norm_wd,
            custom_keys_weight_decay=custom_keys_weight_decay,
            custom_layer_weight_decay=args.custom_layer_wd,
            bias_lr=training_utils.scale_optional_lr(args, args.bias_lr),
            custom_layer_lr_scale=args.custom_layer_lr_scale,
        )
        parameters.extend(projection_parameters)

    criterion = torch.nn.CrossEntropyLoss(label_smoothing=args.smoothing_alpha)

    # Distillation
    if distillation_type == "soft":
        distillation_criterion = torch.nn.KLDivLoss(reduction="batchmean", log_target=True)
    elif distillation_type == "hard":
        distillation_criterion = torch.nn.CrossEntropyLoss()
    elif distillation_type == "deit":
        distillation_criterion = torch.nn.CrossEntropyLoss()
        student.set_distillation_output()
    elif distillation_type == "embedding":
        distillation_criterion = torch.nn.MSELoss(reduction="sum")
    else:
        raise ValueError(f"Unknown KD type: {args.type}")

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

    # Gradient scaler and AMP related tasks
    scaler, amp_dtype = training_utils.get_amp_scaler(device, args.amp, args.amp_dtype)

    # Load states
    if args.load_states is True:
        optimizer.load_state_dict(training_states.optimizer_state)
        training_utils.reset_optimizer_states(optimizer, student, training_states.resized_param_names)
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
            np.linspace(begin_epoch, epochs, scheduler_steps_per_epoch * (epochs - begin_epoch), endpoint=False),
            lrs,
        )
        plt.show()
        raise SystemExit(0)

    #
    # Distributed (DDP) and Model EMA
    #
    if args.model_ema_warmup is not None:
        ema_warmup_steps = args.model_ema_warmup * optimizer_steps_per_epoch
    elif args.warmup_epochs is not None:
        ema_warmup_steps = args.warmup_epochs * optimizer_steps_per_epoch
    elif args.warmup_steps is not None:
        ema_warmup_steps = args.warmup_steps
    else:
        ema_warmup_steps = 0

    if args.model_ema is True:
        logger.debug(f"EMA warmup steps = {ema_warmup_steps}")

    train_student = student
    if distillation_type == "embedding":
        train_student = EmbeddingDistillWrapper(student)

    # Compile networks
    if args.compile is True:
        train_student = torch.compile(train_student, fullgraph=args.compile_fullgraph, mode=args.compile_mode)
        if distillation_type == "embedding":
            teacher.embedding = torch.compile(
                teacher.embedding, fullgraph=args.compile_fullgraph, mode=args.compile_mode
            )
            embedding_projection = torch.compile(
                embedding_projection, fullgraph=args.compile_fullgraph, mode=args.compile_mode
            )
            student = torch.compile(student, fullgraph=args.compile_fullgraph, mode=args.compile_mode)  # For validation
        else:
            teacher = torch.compile(teacher, fullgraph=args.compile_fullgraph, mode=args.compile_mode)
            student = train_student

    elif args.compile_teacher is True:
        if distillation_type == "embedding":
            teacher.embedding = torch.compile(
                teacher.embedding, fullgraph=args.compile_fullgraph, mode=args.compile_mode
            )
        else:
            teacher = torch.compile(teacher, fullgraph=args.compile_fullgraph, mode=args.compile_mode)

    net_without_ddp = student
    no_sync_cm = nullcontext
    if args.distributed is True:
        train_student = torch.nn.parallel.DistributedDataParallel(
            train_student,
            device_ids=training_utils.get_ddp_device_ids(device, device_id),
            find_unused_parameters=args.find_unused_parameters,
            broadcast_buffers=not args.no_broadcast_buffers,
        )
        training_utils.register_ddp_comm_hook(train_student, args.ddp_comm_dtype)
        no_sync_cm = train_student.no_sync
        if distillation_type != "embedding":
            net_without_ddp = train_student.module

    projection_no_sync_cm = nullcontext
    embedding_projection_to_save = None
    if embedding_projection is not None:
        if args.distributed is True and any(p.requires_grad for p in embedding_projection.parameters()):
            embedding_projection = torch.nn.parallel.DistributedDataParallel(
                embedding_projection,
                device_ids=training_utils.get_ddp_device_ids(device, device_id),
                find_unused_parameters=args.find_unused_parameters,
                broadcast_buffers=False,
            )
            training_utils.register_ddp_comm_hook(embedding_projection, args.ddp_comm_dtype)
            projection_no_sync_cm = embedding_projection.no_sync
            embedding_projection_to_save = embedding_projection.module
        else:
            embedding_projection_to_save = embedding_projection

        # Unwrap compiled module for saving
        if hasattr(embedding_projection_to_save, "_orig_mod"):
            embedding_projection_to_save = embedding_projection_to_save._orig_mod

    if args.model_ema is True:
        model_base = net_without_ddp  # Original model without DDP wrapper, will be saved as training state
        model_ema = training_utils.ema_model(args, net_without_ddp, device=device)
        if (args.load_states is True or args.load_ema is True) and training_states.ema_model_state is not None:
            logger.info("Setting model EMA state...")
            if args.compile is True and hasattr(model_ema.module, "_orig_mod") is True:
                model_ema.module._orig_mod.load_state_dict(training_states.ema_model_state)
            else:
                model_ema.module.load_state_dict(training_states.ema_model_state)

            assert training_states.extra_states is not None
            model_ema.n_averaged.copy_(training_states.extra_states["ema_state"]["n_averaged"])

        model_to_save = model_ema.module  # Save EMA model weights as default weights
        eval_model = model_ema  # Use EMA for evaluation

    else:
        model_base = None
        model_to_save = net_without_ddp
        eval_model = student

    if args.compile is True and hasattr(model_to_save, "_orig_mod") is True:
        model_to_save = model_to_save._orig_mod
    if args.compile is True and hasattr(model_base, "_orig_mod") is True:
        model_base = model_base._orig_mod  # type: ignore[union-attr]

    #
    # Misc
    #

    # Print network summary
    net_for_info = net_without_ddp
    if args.compile is True and hasattr(net_without_ddp, "_orig_mod") is True:
        net_for_info = net_without_ddp._orig_mod

    if args.no_summary is False:
        summary = torchinfo.summary(
            net_for_info,
            device=device,
            input_size=sample_shape,
            dtypes=[model_dtype],
            col_names=["input_size", "output_size", "kernel_size", "num_params"],
            depth=4,
            verbose=0,
        )
        if training_utils.is_global_primary(args) is True:
            # Write to stderr, same as all the logs
            print(summary, file=sys.stderr)

    # Training logs
    training_log_path = training_utils.training_log_path(student_name, device, args.experiment)
    logger.info(f"Logging training run at {training_log_path}")
    summary_writer = SummaryWriter(training_log_path)

    signature = get_signature(input_shape=sample_shape, num_outputs=num_outputs)
    file_handler: logging.Handler = logging.NullHandler()
    if training_utils.is_global_primary(args) is True:
        summary_writer.flush()
        fs_ops.write_config(student_name, net_for_info, signature=signature, rgb_stats=rgb_stats)
        file_handler = training_utils.setup_file_logging(training_log_path.joinpath("training.log"))
        training_utils.write_training_args_json(training_log_path, args)
        training_utils.write_training_data_json(
            training_log_path,
            {
                "training_samples": len(training_dataset),
                "validation_samples": len(validation_dataset),
                "classes": lib.class_list_from_class_to_idx(class_to_idx),
            },
        )

    moe_spec = None
    moe_expert_load_accumulator: Optional[training_utils.MoEExpertLoadAccumulator] = None
    if args.moe_training is True:
        moe_model = training_utils.unwrap_compiled_module(net_without_ddp)
        moe_spec = get_moe_spec(moe_model)
        if moe_spec is None:
            raise cli.ValidationError("--moe-training requires a student model with MoE support")

        if moe_spec.requires_expert_bias_update is True:
            moe_expert_load_accumulator = training_utils.MoEExpertLoadAccumulator()
            moe_expert_bias_updater = moe_model.update_moe_expert_biases

    return_moe_training_output = moe_spec is not None and moe_spec.requires_training_output is True

    #
    # Training loop
    #
    optimizer_step = (begin_epoch - 1) * optimizer_steps_per_epoch
    if virtual_epoch_mode is True:
        # Virtual epochs share one continuous loader iterator, so initialize the NaFlex schedule before creating it
        if naflex_batch_processor is not None:
            naflex_batch_processor.set_epoch(begin_epoch)

        # Continue the sampler stream from where the previous run stopped (per rank)
        train_sampler.set_start_sample((begin_epoch - 1) * epoch_num_batches * batch_size)
        train_iter = iter(training_loader)

    top_k = args.top_k
    running_loss = training_utils.SmoothedValue(window_size=64)
    running_moe_aux_loss: Optional[training_utils.SmoothedValue] = None
    if moe_spec is not None and moe_spec.has_auxiliary_loss is True:
        running_moe_aux_loss = training_utils.SmoothedValue(window_size=64)

    running_val_loss = training_utils.SmoothedValue(window_size=1)
    train_accuracy = training_utils.SmoothedValue(window_size=64)
    val_accuracy = training_utils.SmoothedValue(window_size=1)
    train_topk: Optional[training_utils.SmoothedValue] = None
    val_topk: Optional[training_utils.SmoothedValue] = None
    if top_k is not None:
        train_topk = training_utils.SmoothedValue(window_size=64)
        val_topk = training_utils.SmoothedValue(window_size=1)

    logger.info(f"Starting training with learning rate of {last_lr}")
    for epoch in range(begin_epoch, args.stop_epoch):
        tic = time.time()
        train_student.train()
        if embedding_projection is not None:
            embedding_projection.train()

        if naflex_batch_processor is not None and virtual_epoch_mode is False:
            naflex_batch_processor.set_epoch(epoch)

        # Clear metrics
        running_loss.clear()
        if running_moe_aux_loss is not None:
            running_moe_aux_loss.clear()

        running_val_loss.clear()
        train_accuracy.clear()
        val_accuracy.clear()
        if train_topk is not None:
            train_topk.clear()
        if val_topk is not None:
            val_topk.clear()

        if virtual_epoch_mode is False:
            train_sampler.set_epoch(epoch)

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

        for i, (inputs, targets) in batch_iter:
            batch_kwargs: dict[str, torch.Tensor] = {}
            if args.naflex is True:
                inputs, grid_sizes, valid_mask = inputs
                batch_kwargs = {
                    "grid_sizes": grid_sizes.to(device, non_blocking=True),
                    "valid_mask": valid_mask.to(device, non_blocking=True),
                }

            if args.channels_last is True:
                inputs = inputs.to(device, dtype=model_dtype, non_blocking=True, memory_format=torch.channels_last)
            else:
                inputs = inputs.to(device, dtype=model_dtype, non_blocking=True)

            targets = targets.to(device, non_blocking=True)

            optimizer_update = (i == last_batch_idx) or ((i + 1) % grad_accum_steps == 0)
            sync_context = no_sync_cm if optimizer_update is False else nullcontext
            projection_sync_context = projection_no_sync_cm if optimizer_update is False else nullcontext
            if i >= last_accum_start_idx:
                effective_accum_steps = last_accum_steps
            else:
                effective_accum_steps = grad_accum_steps

            # Forward and backward
            with sync_context(), projection_sync_context():
                with torch.amp.autocast(device.type, enabled=args.amp, dtype=amp_dtype):
                    if distillation_type == "embedding":
                        with torch.no_grad():
                            teacher_embedding = teacher.embedding(inputs, **batch_kwargs)
                            teacher_embedding = F.normalize(teacher_embedding, dim=-1)

                        if return_moe_training_output is True:
                            student_output = train_student(inputs, return_moe_training_output=True, **batch_kwargs)
                        else:
                            student_output = train_student(inputs, **batch_kwargs)
                        if return_moe_training_output is True:
                            student_output, moe_training_output = student_output
                            if moe_expert_load_accumulator is not None:
                                moe_expert_load_accumulator.add(moe_training_output["expert_loads"])
                            if moe_spec.has_auxiliary_loss is True:  # type: ignore[union-attr]
                                moe_aux_loss = moe_training_output["auxiliary_loss"]

                        outputs, student_embedding = student_output
                        student_embedding = embedding_projection(student_embedding)  # type: ignore[misc]
                        student_embedding = F.normalize(student_embedding, dim=-1)
                        dist_loss = distillation_criterion(student_embedding, teacher_embedding)
                        dist_loss = dist_loss / student_embedding.size(0)

                    else:
                        with torch.no_grad():
                            teacher_outputs = teacher(inputs, **batch_kwargs)
                            if distillation_type == "soft":
                                teacher_targets = F.log_softmax(teacher_outputs / args.temperature, dim=-1)
                            else:
                                teacher_targets = teacher_outputs.argmax(dim=-1)

                        if return_moe_training_output is True:
                            student_output = train_student(inputs, return_moe_training_output=True, **batch_kwargs)
                        else:
                            student_output = train_student(inputs, **batch_kwargs)
                        if return_moe_training_output is True:
                            student_output, moe_training_output = student_output
                            if moe_expert_load_accumulator is not None:
                                moe_expert_load_accumulator.add(moe_training_output["expert_loads"])
                            if moe_spec.has_auxiliary_loss is True:  # type: ignore[union-attr]
                                moe_aux_loss = moe_training_output["auxiliary_loss"]

                        if distillation_type == "soft":
                            outputs = student_output
                            dist_output = F.log_softmax(outputs / args.temperature, dim=-1)
                            dist_loss = distillation_criterion(dist_output, teacher_targets) * (args.temperature**2)
                        elif distillation_type == "hard":
                            outputs = student_output
                            dist_loss = distillation_criterion(outputs, teacher_targets)
                        elif distillation_type == "deit":
                            outputs, dist_output = torch.unbind(student_output, dim=1)
                            dist_loss = distillation_criterion(dist_output, teacher_targets)
                        else:
                            raise RuntimeError

                    target_loss = criterion(outputs, targets)
                    student_loss = (1 - args.lambda_param) * target_loss + (args.lambda_param * dist_loss)
                    if moe_spec is not None and moe_spec.has_auxiliary_loss is True:
                        raw_loss = student_loss + moe_aux_loss  # pylint: disable=possibly-used-before-assignment
                    else:
                        raw_loss = student_loss

                loss = raw_loss / effective_accum_steps
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

            if optimizer_update is True:
                if scaler is not None:
                    if args.clip_grad_norm is not None:
                        scaler.unscale_(optimizer)
                        params = list(train_student.parameters())
                        if embedding_projection is not None:
                            params += list(embedding_projection.parameters())

                        torch.nn.utils.clip_grad_norm_(params, args.clip_grad_norm)

                    scaler.step(optimizer)
                    scaler.update()
                else:
                    if args.clip_grad_norm is not None:
                        params = list(train_student.parameters())
                        if embedding_projection is not None:
                            params += list(embedding_projection.parameters())

                        torch.nn.utils.clip_grad_norm_(params, args.clip_grad_norm)

                    optimizer.step()

                if moe_expert_load_accumulator is not None:
                    moe_expert_load_accumulator.flush(
                        moe_expert_bias_updater  # pylint: disable=possibly-used-before-assignment
                    )

                optimizer.zero_grad()
                if step_update is True:
                    scheduler.step()

                optimizer_step += 1

            # Exponential moving average
            if args.model_ema is True and optimizer_update is True and optimizer_step % model_ema_steps == 0:
                model_ema.update_parameters(student)
                if ema_warmup_steps > 0 and optimizer_step <= ema_warmup_steps:
                    # Reset ema buffer to keep copying weights during warmup period
                    model_ema.n_averaged.fill_(0)

            # Statistics
            running_loss.update(student_loss.detach(), n=outputs.size(0))
            if running_moe_aux_loss is not None:
                running_moe_aux_loss.update(moe_aux_loss.detach())

            if targets.ndim == 2:
                targets = targets.argmax(dim=1)

            if train_topk is None:
                train_accuracy.update(training_utils.accuracy(targets, outputs.detach()), n=outputs.size(0))
            else:
                topk_values = training_utils.topk_accuracy(targets, outputs.detach(), topk=(1, top_k))
                train_accuracy.update(topk_values[0], n=outputs.size(0))
                train_topk.update(topk_values[1], n=outputs.size(0))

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
                if running_moe_aux_loss is not None:
                    running_moe_aux_loss.synchronize_between_processes(device)

                train_accuracy.synchronize_between_processes(device)
                if train_topk is not None:
                    train_topk.synchronize_between_processes(device)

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
                    log.info(
                        f"[Trn] Epoch {epoch}/{epochs-1}, iter {i+1}/{last_batch_idx+1}  "
                        f"Accuracy: {train_accuracy.avg:.4f}"
                    )
                    if train_topk is not None:
                        log.info(
                            f"[Trn] Epoch {epoch}/{epochs-1}, iter {i+1}/{last_batch_idx+1}  "
                            f"Accuracy@{top_k}: {train_topk.avg:.4f}"
                        )

                if training_utils.is_global_primary(args) is True:
                    performance = {"training_accuracy": train_accuracy.avg}
                    if train_topk is not None:
                        performance[f"training_accuracy@{top_k}"] = train_topk.avg

                    summary_writer.add_scalars(
                        "loss",
                        {"training": running_loss.avg},
                        ((epoch - 1) * epoch_samples) + ((i + 1) * batch_size * args.world_size),
                    )
                    if running_moe_aux_loss is not None:
                        summary_writer.add_scalars(
                            "loss",
                            {"moe_auxiliary": running_moe_aux_loss.avg},
                            ((epoch - 1) * epoch_samples) + ((i + 1) * batch_size * args.world_size),
                        )
                    summary_writer.add_scalars(
                        "performance",
                        performance,
                        ((epoch - 1) * epoch_samples) + ((i + 1) * batch_size * args.world_size),
                    )

            # Update progress bar
            progress.update(n=batch_size * args.world_size)

        progress.close()

        # Epoch training metrics
        logger.info(f"[Trn] Epoch {epoch}/{epochs-1} training_loss: {running_loss.global_avg:.4f}")
        if running_moe_aux_loss is not None:
            logger.info(
                f"[Trn] Epoch {epoch}/{epochs-1} training_moe_auxiliary_loss: {running_moe_aux_loss.global_avg:.4f}"
            )
        logger.info(f"[Trn] Epoch {epoch}/{epochs-1} training_accuracy: {train_accuracy.global_avg:.4f}")
        if train_topk is not None:
            logger.info(f"[Trn] Epoch {epoch}/{epochs-1} training_accuracy@{top_k}: {train_topk.global_avg:.4f}")

        # Validation
        eval_model.eval()
        progress = tqdm(
            desc=f"Epoch {epoch}/{epochs-1}",
            total=len(validation_dataset),
            leave=False,
            disable=disable_tqdm,
            unit="samples",
            initial=0,
        )
        with training_utils.single_handler_logging(logger, file_handler, enabled=not disable_tqdm) as log:
            log.info(f"[Val] Starting validation for epoch {epoch}/{epochs-1}...")

        epoch_start = time.time()
        with torch.inference_mode():
            for inputs, targets in validation_loader:
                batch_kwargs = {}
                if args.naflex is True:
                    inputs, grid_sizes, valid_mask = inputs
                    batch_kwargs = {
                        "grid_sizes": grid_sizes.to(device, non_blocking=True),
                        "valid_mask": valid_mask.to(device, non_blocking=True),
                    }

                if args.channels_last is True:
                    inputs = inputs.to(device, dtype=model_dtype, non_blocking=True, memory_format=torch.channels_last)
                else:
                    inputs = inputs.to(device, dtype=model_dtype, non_blocking=True)

                targets = targets.to(device, non_blocking=True)
                with torch.amp.autocast(device.type, enabled=args.amp, dtype=amp_dtype):
                    outputs = eval_model(inputs, **batch_kwargs)
                    val_loss = criterion(outputs, targets)

                # Statistics
                running_val_loss.update(val_loss.detach(), n=outputs.size(0))
                if val_topk is None:
                    val_accuracy.update(training_utils.accuracy(targets, outputs), n=outputs.size(0))
                else:
                    topk_values = training_utils.topk_accuracy(targets, outputs, topk=(1, top_k))
                    val_accuracy.update(topk_values[0], n=outputs.size(0))
                    val_topk.update(topk_values[1], n=outputs.size(0))

                # Update progress bar
                progress.update(n=outputs.size(0) * args.world_size)

        time_now = time.time()
        rate = len(validation_dataset) / (time_now - epoch_start)
        with training_utils.single_handler_logging(logger, file_handler, enabled=not disable_tqdm) as log:
            log.info(
                f"[Val] Epoch {epoch}/{epochs-1} "
                f"Elapsed: {format_duration(time_now-epoch_start)}  "
                f"R: {rate:.1f} samples/s"
            )

        progress.close()

        running_val_loss.synchronize_between_processes(device)
        val_accuracy.synchronize_between_processes(device)
        if val_topk is not None:
            val_topk.synchronize_between_processes(device)

        epoch_val_loss = running_val_loss.global_avg
        epoch_val_accuracy = val_accuracy.global_avg
        if val_topk is not None:
            epoch_val_topk = val_topk.global_avg
        else:
            epoch_val_topk = None

        # Write statistics
        if training_utils.is_global_primary(args) is True:
            summary_writer.add_scalars("loss", {"validation": epoch_val_loss}, epoch * epoch_samples)
            performance = {"validation_accuracy": epoch_val_accuracy}
            if epoch_val_topk is not None:
                performance[f"validation_accuracy@{top_k}"] = epoch_val_topk

            summary_writer.add_scalars("performance", performance, epoch * epoch_samples)

        # Epoch validation metrics
        logger.info(f"[Val] Epoch {epoch}/{epochs-1} validation_loss (target only): {epoch_val_loss:.4f}")
        logger.info(f"[Val] Epoch {epoch}/{epochs-1} validation_accuracy: {epoch_val_accuracy:.4f}")
        if epoch_val_topk is not None:
            logger.info(f"[Val] Epoch {epoch}/{epochs-1} validation_accuracy@{top_k}: {epoch_val_topk:.4f}")

        # Learning rate scheduler update
        if step_update is False:
            scheduler.step()
        if last_lr != float(max(scheduler.get_last_lr())):
            last_lr = float(max(scheduler.get_last_lr()))
            logger.info(f"Updated learning rate to: {last_lr}")

        # Checkpoint model
        if epoch % args.save_frequency == 0:
            extra_states = {}
            if args.model_ema is True:
                extra_states["ema_state"] = {"n_averaged": model_ema.n_averaged}
            if embedding_projection_to_save is not None:
                extra_states["embedding_projection"] = embedding_projection_to_save.state_dict()

            training_utils.save_training_checkpoint(
                args,
                student_name,
                epoch,
                model_to_save,
                signature,
                class_to_idx,
                rgb_stats,
                optimizer,
                scheduler,
                scaler,
                model_base,
                fsdp_mode=False,
                **extra_states,
            )
            if args.keep_last is not None and training_utils.is_global_primary(args) is True:
                fs_ops.clean_checkpoints(student_name, args.keep_last)

        # Epoch timing
        toc = time.time()
        logger.info(f"Total time: {format_duration(toc - tic)}")
        logger.info("---")

    summary_writer.close()

    # Checkpoint model
    extra_states = {}
    if args.model_ema is True:
        extra_states["ema_state"] = {"n_averaged": model_ema.n_averaged}
    if embedding_projection_to_save is not None:
        extra_states["embedding_projection"] = embedding_projection_to_save.state_dict()

    training_utils.save_training_checkpoint(
        args,
        student_name,
        epoch,
        model_to_save,
        signature,
        class_to_idx,
        rgb_stats,
        optimizer,
        scheduler,
        scaler,
        model_base,
        fsdp_mode=False,
        **extra_states,
    )

    training_utils.shutdown_distributed_mode(args)


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Train classification model using Knowledge Distillation",
        epilog=(
            "Usage examples\n"
            "==============\n"
            "A typical 'soft' distillation:\n"
            "torchrun --nproc_per_node=2 train_kd.py \\\n"
            "    --type soft \\\n"
            "    --teacher vit_l16 \\\n"
            "    --student tiny_vit_5m \\\n"
            "    --temperature 3.5 \\\n"
            "    --batch-size 32 \\\n"
            "    --opt adamw \\\n"
            "    --clip-grad-norm 5 \\\n"
            "    --lr 0.002 \\\n"
            "    --wd 0.01 \\\n"
            "    --norm-wd 0 \\\n"
            "    --lr-scheduler cosine \\\n"
            "    --lr-cosine-min 1e-7 \\\n"
            "    --warmup-epochs 5 \\\n"
            "    --smoothing-alpha 0.1 \\\n"
            "    --amp --amp-dtype bfloat16 \\\n"
            "    --compile \\\n"
            "    --wds \\\n"
            "    --wds-info data/intermediate_packed/_info.json \\\n"
            "    --wds-class-file data/intermediate_packed/classes.txt\n"
            "\n"
            "DeiT-style distillation:\n"
            "torchrun --nproc_per_node=2 train_kd.py \\\n"
            "    --type deit \\\n"
            "    --teacher regnet_y_8g \\\n"
            "    --student deit_s16 \\\n"
            "    --batch-size 64 \\\n"
            "    --opt adamw \\\n"
            "    --clip-grad-norm 1 \\\n"
            "    --lr 0.0005 \\\n"
            "    --wd 0.05 \\\n"
            "    --norm-wd 0 \\\n"
            "    --lr-scheduler cosine \\\n"
            "    --epochs 300 \\\n"
            "    --warmup-epochs 5 \\\n"
            "    --aug-level 8 \\\n"
            "    --smoothing-alpha 0.1 \\\n"
            "    --mixup-alpha 0.8 \\\n"
            "    --model-ema \\\n"
            "    --ra-sampler --ra-reps 2 \\\n"
            "    --amp \\\n"
            "    --compile\n"
        ),
        formatter_class=cli.ArgumentHelpFormatter,
    )
    parser.add_argument("--type", type=str, choices=typing.get_args(DistType), help="type of distillation")
    parser.add_argument("--teacher", type=str, help="the teacher network")
    parser.add_argument("--teacher-tag", type=str, help="teacher training log tag (loading only)")
    parser.add_argument(
        "--teacher-model-config",
        action=cli.FlexibleDictAction,
        help=(
            "override the teacher model default configuration, accepts key-value pairs or JSON "
            "('drop_path_rate=0.2' or '{\"units\": [3, 24, 36, 3], \"dropout\": 0.2}'"
        ),
    )
    parser.add_argument("--pts", default=False, action="store_true", help="load torchscript teacher")
    parser.add_argument("--pt2", default=False, action="store_true", help="load pt2 teacher")
    parser.add_argument("--teacher-epoch", type=int, help="load teacher weights from selected epoch")
    parser.add_argument("--student", type=str, help="the student network to train")
    parser.add_argument("--student-tag", type=str, help="add student training logs tag")
    parser.add_argument(
        "--student-model-config",
        action=cli.FlexibleDictAction,
        help=(
            "override the student model default configuration, accepts key-value pairs or JSON "
            "('drop_path_rate=0.2' or '{\"units\": [3, 24, 36, 3], \"dropout\": 0.2}'"
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=5.0,
        help="controls the smoothness of the output distributions (only used in 'soft')",
    )
    parser.add_argument("--lambda-param", type=float, default=0.5, help="importance of the distillation loss")
    parser.add_argument(
        "--moe-training",
        default=False,
        action="store_true",
        help="enable student MoE training behavior, including auxiliary balancing losses and expert-bias updates",
    )
    training_cli.add_freeze_args(parser, model=True, unfreeze_features=True)
    training_cli.add_optimization_args(parser)
    training_cli.add_lr_wd_args(parser)
    training_cli.add_lr_scheduler_args(parser)
    training_cli.add_training_schedule_args(parser)
    training_cli.add_ema_args(parser)
    training_cli.add_batch_norm_args(parser)
    training_cli.add_input_args(
        parser, size_help="image size (defaults to teacher network size) shared by both networks", naflex=True
    )
    training_cli.add_data_aug_args(parser, smoothing_alpha=True, mixup_cutmix=True)
    training_cli.add_dataloader_args(parser, ra_sampler=True)
    training_cli.add_precision_args(parser, channels_last=True)
    training_cli.add_grad_checkpointing_args(parser)
    training_cli.add_compile_args(parser, teacher=True)
    training_cli.add_checkpoint_args(parser, default_save_frequency=5, load_ema=True)
    training_cli.add_distributed_args(parser)
    training_cli.add_logging_and_debug_args(parser, classification=True)
    training_cli.add_training_data_args(parser, allow_empty=True)

    return parser


def validate_args(args: argparse.Namespace) -> None:
    args.data_path = str(args.data_path)
    args.val_path = str(args.val_path)
    args.size = cli.parse_size(args.size)

    # This will capture the common argument mistakes
    training_cli.common_args_validation(args)

    # Script specific checks
    if args.type is None:
        raise cli.ValidationError("--type is required")
    if args.teacher is None:
        raise cli.ValidationError("--teacher is required")
    if args.student is None:
        raise cli.ValidationError("--student is required")
    if registry.exists(args.teacher, task=Task.IMAGE_CLASSIFICATION) is False:
        raise cli.ValidationError(f"--teacher {args.teacher} not supported, see list-models tool for available options")
    if registry.exists(args.student, task=Task.IMAGE_CLASSIFICATION) is False:
        raise cli.ValidationError(f"--student {args.student} not supported, see list-models tool for available options")

    if args.freeze_stages is not None and registry.exists(args.student, net_type=DetectorBackbone) is False:
        raise cli.ValidationError(
            "--freeze-stages only supported on detector backbone type student networks, "
            "see list-models tool for available options"
        )

    if args.type == "embedding" and (args.pts is True or args.pt2 is True):
        raise cli.ValidationError("--type embedding does not support --pts or --pt2 teachers")
    if get_network_name(args.teacher, tag=args.teacher_tag) == get_network_name(args.student, tag=args.student_tag):
        raise cli.ValidationError("--student and --student-tag must differ from the teacher, set a --student-tag")
    if args.wds_extra_shuffle is True and (args.mixup_alpha is not None or args.cutmix is True):
        raise cli.ValidationError("--wds-extra-shuffle cannot be used with --mixup-alpha or --cutmix")
    if args.type == "embedding" and args.freeze_body is True and args.unfreeze_features is False:
        raise cli.ValidationError("--type embedding with --freeze-body requires --unfreeze-features")

    if args.smoothing_alpha < 0 or args.smoothing_alpha >= 0.5:
        raise cli.ValidationError(f"--smoothing-alpha must be in range of [0, 0.5), got {args.smoothing_alpha}")
    if args.moe_training is True:
        if args.batch_size % 8 != 0:
            raise cli.ValidationError("--moe-training requires local --batch-size to be divisible by 8")
        if args.drop_last is False:
            raise cli.ValidationError("--moe-training requires --drop-last")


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
