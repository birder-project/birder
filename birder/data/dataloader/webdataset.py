import logging
import math
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from typing import Any
from typing import Optional

import webdataset as wds
from torch.utils.data import DataLoader

from birder.data.datasets.webdataset import SeededShuffle

logger = logging.getLogger(__name__)


def _check_wds_shard_split(
    dataset: wds.DataPipeline, num_shards: Optional[int], world_size: int, num_workers: int, exact: bool
) -> None:
    if num_shards is None:
        if len(dataset.pipeline) == 0 or isinstance(dataset.pipeline[0], wds.SimpleShardList) is False:
            return

        num_shards = len(dataset.pipeline[0])

    if num_shards == 0:
        return

    if num_shards < world_size:
        raise ValueError(
            f"WDS requires at least one shard per distributed rank, got {num_shards} shards for world_size "
            f"{world_size}; ranks without shards yield no batches and stall distributed training"
        )

    if exact is True:
        return

    # Shards are split by rank first, then by worker. Workers without shards stop immediately and do not
    # affect sampling, only active workers with unequal shard counts do.
    workers_per_rank = max(1, num_workers)
    balanced_multiple = world_size * workers_per_rank
    if num_shards % world_size != 0:
        logger.warning(
            f"WDS shard count ({num_shards}) is not divisible by world_size ({world_size}), ranks receive uneven "
            "shard counts, so samples from some shards are seen more often than others. "
            f"Use a multiple of {balanced_multiple} equally sized shards for balanced sampling"
        )
        return

    shards_per_rank = num_shards // world_size
    active_workers = min(workers_per_rank, shards_per_rank)
    if shards_per_rank % active_workers != 0:
        logger.warning(
            f"WDS shards per rank ({shards_per_rank}) is not divisible by the number of workers "
            f"({active_workers}), workers receive uneven shard counts, so samples from some shards are seen more "
            "often than others. "
            f"Use a multiple of {balanced_multiple} equally sized shards for balanced sampling"
        )
    elif active_workers < workers_per_rank:
        logger.info(
            f"WDS shards per rank ({shards_per_rank}) is smaller than the number of workers ({workers_per_rank}), "
            f"idle workers per rank: {workers_per_rank - active_workers}"
        )


def make_wds_loader(
    dataset: wds.WebDataset,
    batch_size: int,
    num_workers: int,
    prefetch_factor: Optional[int],
    collate_fn: Optional[Callable[..., Any]],
    world_size: int,
    pin_memory: bool,
    drop_last: bool = False,
    persistent_workers: bool = False,
    shuffle: bool = False,
    *,
    exact: bool = False,
    infinite: bool = False,
    batcher: Optional[Callable[[Iterable[tuple[Any, ...]]], Iterator[tuple[Any, ...]]]] = None,
    num_shards: Optional[int] = None,
) -> DataLoader:
    assert exact is False or infinite is False

    if (batcher is None) != (num_shards is None):
        raise ValueError("batcher and num_shards must be provided together")
    if batcher is not None and num_shards is not None:
        if num_shards <= 0:
            raise ValueError(f"num_shards must be positive, got {num_shards}")

        max_active_workers = num_shards // world_size
        if max_active_workers == 0:
            raise ValueError("Custom WDS batching requires at least one shard per distributed rank")
        if num_workers > 0 and num_workers > max_active_workers:
            logger.warning(
                f"Reducing WDS workers from {num_workers} to {max_active_workers} to keep custom batches aligned "
                "across distributed ranks"
            )
            num_workers = max_active_workers

    _check_wds_shard_split(dataset, num_shards, world_size, num_workers, exact)

    if infinite is True:
        dataset_iterable = dataset.repeat()
    elif exact is False:
        dataset_iterable = dataset.repeat()
    else:
        dataset_iterable = dataset

    web_loader_batch_size: Optional[int] = batch_size
    web_loader_collate_fn = collate_fn
    web_loader_drop_last = drop_last
    if batcher is not None:
        # DataPipeline.repeat() repeats the complete pipeline, including stages composed after it. Wrap the repeated
        # dataset so the custom batcher sees one continuous stream instead of a separate tail for every repetition.
        dataset_iterable = wds.DataPipeline(dataset_iterable, batcher)
        web_loader_batch_size = None
        web_loader_collate_fn = None
        web_loader_drop_last = False  # The custom batcher owns the batch boundary and handles drop_last itself

    dataloader = wds.WebLoader(
        dataset_iterable,
        batch_size=web_loader_batch_size,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        collate_fn=web_loader_collate_fn,
        pin_memory=pin_memory,
        drop_last=web_loader_drop_last,
        persistent_workers=persistent_workers,
    )
    if shuffle is True:
        logger.info("WDS extra shuffle enabled: applying global batch-level shuffling")
        dataloader = dataloader.unbatched().compose(SeededShuffle(1000)).batched(batch_size)

    dataloader.batch_size = batch_size
    if drop_last is True:
        epoch_size = math.floor(len(dataset) / (batch_size * world_size))
    else:
        epoch_size = math.ceil(len(dataset) / (batch_size * world_size))

    if epoch_size == 0 and exact is False and infinite is False:
        # WebDataset treats with_epoch(0) as unlimited, the epoch would never end
        raise ValueError(
            f"WDS dataset has {len(dataset)} samples, fewer than one global batch ({batch_size * world_size}) "
            "with drop_last, so an epoch has no batches"
        )

    dataloader = dataloader.with_length(epoch_size, silent=True)
    if exact is False and infinite is False:
        dataloader = dataloader.with_epoch(epoch_size)

    return dataloader
