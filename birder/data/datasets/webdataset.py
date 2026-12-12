import logging
import os
import random
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from typing import Literal
from typing import Optional

import torch
import webdataset as wds
from PIL import Image
from torchvision import tv_tensors
from torchvision.datasets.folder import IMG_EXTENSIONS
from torchvision.io import ImageReadMode
from torchvision.io import decode_image
from torchvision.transforms.v2 import functional as F

from birder.common import fs_ops
from birder.common.training_utils import reduce_across_processes
from birder.conf import settings
from birder.data.datasets.directory import ImageLoaderName
from birder.data.transforms.mosaic import mosaic_fixed_grid
from birder.data.transforms.mosaic import mosaic_random_center

logger = logging.getLogger(__name__)

WDS_SHUFFLE_SIZE = int(os.environ.get("WDS_SHUFFLE_SIZE", 4000))
WDS_INITIAL_SIZE = int(os.environ.get("WDS_INITIAL_SIZE", 1000))
WDS_SHARD_SHUFFLE_SIZE = 500

WDSImageDecoder = Callable[[str, bytes], Any]
WDSImageDecoderSpec = ImageLoaderName | WDSImageDecoder


def decode_sample_name(item: tuple[str, str, Any, int]) -> tuple[str, Any, int]:
    sample_name = item[0] + "/" + item[1]
    return (sample_name, item[2], item[3])


def decode_fake_cls(item: tuple[Any, ...]) -> tuple[Any, ...]:
    return (*item, settings.NO_LABEL)


def wds_rgb_decoder(key: str, data: bytes) -> Optional[torch.Tensor]:
    if key.endswith(IMG_EXTENSIONS) is False:
        return None

    tensor = torch.frombuffer(bytearray(data), dtype=torch.uint8)
    return decode_image(tensor, mode=ImageReadMode.RGB)


def wds_gray_decoder(key: str, data: bytes) -> Optional[torch.Tensor]:
    if key.endswith(IMG_EXTENSIONS) is False:
        return None

    tensor = torch.frombuffer(bytearray(data), dtype=torch.uint8)
    return decode_image(tensor, mode=ImageReadMode.GRAY)


def get_wds_image_decoder(
    name: ImageLoaderName, channels: int = settings.DEFAULT_NUM_CHANNELS
) -> str | WDSImageDecoder:
    if name == "tv":
        if channels == 1:
            return wds_gray_decoder
        if channels == 3:
            return wds_rgb_decoder
    if name == "pil":
        if channels == 1:
            return "pill"  # WebDataset PIL grayscale decoder
        if channels == 3:
            return "pil"

    raise ValueError(f"Unsupported image decoder '{name}' with channels={channels}")


def identity(x: Any) -> Any:
    return x


def get_wds_num_shards(dataset: wds.DataPipeline) -> int:
    """Return the number of source shards in a WebDataset pipeline"""

    return len(dataset.pipeline[0])


def _base_seed() -> int:
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None:
        return worker_info.seed  # type: ignore[no-any-return]

    return torch.initial_seed()  # type: ignore[no-any-return]


class ShuffledWorkerSplitter:
    """
    WebDataset worker splitter that also shuffles the shards assigned to the worker

    The built-in WebDataset shard shuffle reseeds with a seed fixed at construction on every pass,
    so each worker reads its shards in the same order every epoch. With fixed-length epochs, the same
    trailing shards are then skipped every epoch.

    The seed here combines the DataLoader worker seed, which PyTorch draws from the torch RNG on every
    non-persistent loader iteration, with a pass counter that advances on every pipeline pass. Shard order
    therefore changes every epoch for persistent workers, non-persistent workers and the main process,
    while remaining reproducible with a fixed torch seed.
    """

    def __init__(self, bufsize: int, initial: int = 100) -> None:
        self.bufsize = bufsize
        self.initial = initial
        self.passes = 0

    def __call__(self, src: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        rng = random.Random(f"{_base_seed()}:{self.passes}")
        self.passes += 1
        yield from wds.shuffle(self.bufsize, self.initial, rng=rng)(wds.split_by_worker(src))


class SeededShuffle:
    """
    Sample-level shuffle with a deterministic generator per worker and pipeline pass

    WebDataset's shuffle seeds itself from the process id and time when no generator is given,
    so sample order is not reproducible with a fixed seed. Seeded like ShuffledWorkerSplitter.
    """

    def __init__(self, bufsize: int, initial: int = 100) -> None:
        self.bufsize = bufsize
        self.initial = initial
        self.passes = 0

    def __call__(self, src: Iterable[Any]) -> Iterator[Any]:
        rng = random.Random(f"{_base_seed()}:samples:{self.passes}")
        self.passes += 1
        yield from wds.shuffle(self.bufsize, self.initial, rng=rng)(src)


def _wds_workersplitter(shuffle: bool) -> Callable[[Iterable[dict[str, Any]]], Iterator[dict[str, Any]]]:
    if shuffle is True:
        return ShuffledWorkerSplitter(WDS_SHARD_SHUFFLE_SIZE)

    return wds.split_by_worker  # type: ignore[no-any-return]


def make_wds_dataset(
    wds_path: str | list[str],
    dataset_size: int,
    shuffle: bool,
    samples_names: bool,
    transform: Optional[Callable[..., torch.Tensor]],
    image_decoder: WDSImageDecoderSpec = "tv",
    channels: int = settings.DEFAULT_NUM_CHANNELS,
    *,
    cls_key: Optional[str] = "cls",
    cache_dir: Optional[str] = None,
    shuffle_buffer_size: Optional[int] = None,
    shuffle_initial_size: Optional[int] = None,
) -> torch.utils.data.IterableDataset:
    dataset = wds.WebDataset(
        wds_path,
        shardshuffle=False,
        nodesplitter=wds.split_by_node,
        workersplitter=_wds_workersplitter(shuffle),
        cache_dir=cache_dir,
        empty_check=False,
    )
    if shuffle is True:
        if shuffle_buffer_size is None:
            shuffle_buffer_size = WDS_SHUFFLE_SIZE
        if shuffle_initial_size is None:
            shuffle_initial_size = WDS_INITIAL_SIZE

        logger.debug(f"Using buffer size of {shuffle_buffer_size} for shuffle with {shuffle_initial_size} initial size")
        dataset = dataset.compose(SeededShuffle(shuffle_buffer_size, initial=shuffle_initial_size))

    return_keys = ["jpeg;jpg;png;webp"]
    if cls_key is not None:
        return_keys = return_keys + [cls_key]
    if samples_names is True:
        return_keys = ["__url__", "__key__"] + return_keys

    if isinstance(image_decoder, str):
        decoder = get_wds_image_decoder(image_decoder, channels)
    else:
        decoder = image_decoder

    dataset = dataset.with_length(dataset_size, silent=True).decode(decoder).to_tuple(*return_keys)

    if cls_key is None:
        dataset = dataset.map(decode_fake_cls)

    if samples_names is True:
        dataset = dataset.map(decode_sample_name)
        if transform is not None:
            dataset = dataset.map_tuple(identity, transform, identity)
    else:
        if transform is not None:
            dataset = dataset.map_tuple(transform, identity)

    return dataset


def decode_detection_target(
    item: tuple[Any, ...], label_remap: Optional[dict[int, int]] = None, drop_crowds: bool = False
) -> tuple[Any, ...]:
    image = item[0]
    target = item[1]
    canvas_size = tuple(image.shape[-2:])

    raw_boxes = target["boxes"]
    raw_labels = target["labels"]
    if drop_crowds is True and "iscrowd" in target:
        # Crowd annotations mark a group of objects, they are not trained on as regular objects
        keep = [crowd == 0 for crowd in target["iscrowd"]]
        raw_boxes = [box for box, k in zip(raw_boxes, keep) if k is True]
        raw_labels = [label for label, k in zip(raw_labels, keep) if k is True]

    if len(raw_boxes) > 0:
        if label_remap is not None:
            raw_labels = [label_remap[label] for label in raw_labels]

        boxes = tv_tensors.BoundingBoxes(raw_boxes, format=tv_tensors.BoundingBoxFormat.XYXY, canvas_size=canvas_size)
        labels = torch.tensor(raw_labels, dtype=torch.int64)
    else:
        boxes = tv_tensors.BoundingBoxes(
            torch.zeros((0, 4), dtype=torch.float32), format=tv_tensors.BoundingBoxFormat.XYXY, canvas_size=canvas_size
        )
        labels = torch.zeros((0,), dtype=torch.int64)

    return (image, {"image_id": target["image_id"], "boxes": boxes, "labels": labels})


def decode_detection_sample(
    item: tuple[Any, ...], label_remap: Optional[dict[int, int]] = None, drop_crowds: bool = False
) -> tuple[Any, ...]:
    if len(item) == 4:
        sample_name = item[0] + "/" + item[1]
        image, target = decode_detection_target((item[2], item[3]), label_remap=label_remap)

        # COCO evaluation metadata, area is in original-image units
        for key, dtype in (("iscrowd", torch.int64), ("area", torch.float32)):
            if key in item[3]:
                target[key] = torch.tensor(item[3][key], dtype=dtype)

        orig_size = tuple(image.shape[-2:])
        return (sample_name, image, target, orig_size)

    image, target = decode_detection_target(item, label_remap=label_remap, drop_crowds=drop_crowds)
    orig_size = tuple(image.shape[-2:])
    return (image, target, orig_size)


class WdsMosaicBuffer:
    """
    Per-worker mosaic buffer for WebDataset streaming detection pipelines

    Maintains a small buffer of decoded samples per DataLoader worker. When a mosaic
    is triggered, the incoming image is combined with 3 randomly sampled buffer images.
    One of the 3 sampled images is evicted, and the incoming image does not enter the
    buffer. When no mosaic occurs, the incoming image may enter the buffer (always if
    not full, with probability 0.5 if full - evicting a random entry).
    """

    def __init__(
        self,
        mosaic_prob: float,
        mosaic_fn: Callable[..., tuple[Image.Image, dict[str, Any]]],
        output_size: tuple[int, int],
        fill_value: int | tuple[int, int, int],
        transforms: Callable[..., Any],
        mosaic_transforms: Callable[..., Any],
        buffer_size: int = 32,
    ) -> None:
        self.mosaic_prob = mosaic_prob
        self.mosaic_fn = mosaic_fn
        self.output_size = output_size
        self.fill_value = fill_value
        self.transforms = transforms
        self.mosaic_transforms = mosaic_transforms
        self.buffer_size = buffer_size
        self.min_buffer_for_mosaic = 3
        self.buffer: list[tuple[torch.Tensor, dict[str, Any]]] = []

    def __call__(self, source: Iterable[tuple[torch.Tensor, dict[str, Any]]]) -> Iterator[tuple[Any, ...]]:
        for image, target in source:
            if len(self.buffer) >= self.min_buffer_for_mosaic and torch.rand(()).item() < self.mosaic_prob:
                indices = torch.randperm(len(self.buffer))[: self.min_buffer_for_mosaic].tolist()
                images = [F.to_pil_image(image)] + [F.to_pil_image(self.buffer[i][0]) for i in indices]
                targets = [target] + [self.buffer[i][1] for i in indices]

                # Evict one of the sampled entries, incoming image does not enter buffer
                evict_idx = indices[torch.randint(self.min_buffer_for_mosaic, (1,)).item()]
                del self.buffer[evict_idx]

                mosaic_img, mosaic_tgt = self.mosaic_fn(images, targets, self.output_size, self.fill_value)
                yield self.mosaic_transforms(mosaic_img, mosaic_tgt)
            else:
                # Try to insert the incoming image into the buffer
                if len(self.buffer) < self.buffer_size:
                    self.buffer.append((image, target))
                elif torch.rand(()).item() < 0.5:
                    evict_idx = torch.randint(len(self.buffer), (1,)).item()
                    self.buffer[evict_idx] = (image, target)

                yield self.transforms(image, target)


def make_wds_mosaic_detection_dataset(
    wds_path: str | list[str],
    dataset_size: int,
    transform: Callable[..., Any],
    mosaic_transforms: Callable[..., Any],
    mosaic_prob: float,
    mosaic_type: Literal["fixed_grid", "random_center"],
    output_size: tuple[int, int],
    fill_value: int | tuple[int, int, int],
    *,
    label_remap: Optional[dict[int, int]] = None,
    cache_dir: Optional[str] = None,
    shuffle_buffer_size: Optional[int] = None,
    shuffle_initial_size: Optional[int] = None,
    mosaic_buffer_size: int = 32,
) -> torch.utils.data.IterableDataset:
    if shuffle_buffer_size is None:
        shuffle_buffer_size = WDS_SHUFFLE_SIZE
    if shuffle_initial_size is None:
        shuffle_initial_size = WDS_INITIAL_SIZE

    logger.debug(f"Using buffer size of {shuffle_buffer_size} for shuffle with {shuffle_initial_size} initial size")

    dataset = wds.WebDataset(
        wds_path,
        shardshuffle=False,
        nodesplitter=wds.split_by_node,
        workersplitter=_wds_workersplitter(True),
        cache_dir=cache_dir,
        empty_check=False,
    )
    dataset = dataset.compose(SeededShuffle(shuffle_buffer_size, initial=shuffle_initial_size))
    dataset = dataset.decode(wds_rgb_decoder).to_tuple("jpeg;jpg;png;webp", "json")
    dataset = dataset.map(lambda item: decode_detection_target(item, label_remap=label_remap, drop_crowds=True))

    mosaic_fn = mosaic_fixed_grid if mosaic_type == "fixed_grid" else mosaic_random_center
    buffer = WdsMosaicBuffer(
        mosaic_prob=mosaic_prob,
        mosaic_fn=mosaic_fn,
        output_size=output_size,
        fill_value=fill_value,
        transforms=transform,
        mosaic_transforms=mosaic_transforms,
        buffer_size=mosaic_buffer_size,
    )
    dataset = dataset.compose(buffer)
    dataset = dataset.with_length(dataset_size, silent=True)

    return dataset


def make_wds_detection_dataset(
    wds_path: str | list[str],
    dataset_size: int,
    shuffle: bool,
    transform: Callable[..., torch.Tensor],
    *,
    samples_names: bool = False,
    return_orig_sizes: bool = False,
    label_remap: Optional[dict[int, int]] = None,
    drop_crowds: bool = False,
    cache_dir: Optional[str] = None,
    shuffle_buffer_size: Optional[int] = None,
    shuffle_initial_size: Optional[int] = None,
) -> torch.utils.data.IterableDataset:
    if drop_crowds is True and samples_names is True:
        raise ValueError("drop_crowds cannot be used with samples_names")

    dataset = wds.WebDataset(
        wds_path,
        shardshuffle=False,
        nodesplitter=wds.split_by_node,
        workersplitter=_wds_workersplitter(shuffle),
        cache_dir=cache_dir,
        empty_check=False,
    )
    if shuffle is True:
        if shuffle_buffer_size is None:
            shuffle_buffer_size = WDS_SHUFFLE_SIZE
        if shuffle_initial_size is None:
            shuffle_initial_size = WDS_INITIAL_SIZE

        logger.debug(f"Using buffer size of {shuffle_buffer_size} for shuffle with {shuffle_initial_size} initial size")
        dataset = dataset.compose(SeededShuffle(shuffle_buffer_size, initial=shuffle_initial_size))

    return_keys = ["jpeg;jpg;png;webp", "json"]
    if samples_names is True:
        return_keys = ["__url__", "__key__"] + return_keys

    dataset = dataset.with_length(dataset_size, silent=True).decode(wds_rgb_decoder).to_tuple(*return_keys)
    dataset = dataset.map(lambda item: decode_detection_sample(item, label_remap=label_remap, drop_crowds=drop_crowds))

    if samples_names is True:
        if return_orig_sizes is True:
            dataset = dataset.map(lambda item: (item[0], *transform(item[1], item[2]), item[3]))
        else:
            dataset = dataset.map(lambda item: (item[0], *transform(item[1], item[2])))
    else:
        if return_orig_sizes is True:
            dataset = dataset.map(lambda item: (*transform(item[0], item[1]), item[2]))
        else:
            dataset = dataset.map(lambda item: transform(item[0], item[1]))

    return dataset


def wds_size(wds_path: str, device: torch.device, select_suffix: str | tuple[str, ...] = "cls") -> int:
    dataset = wds.WebDataset(
        wds_path,
        shardshuffle=False,
        select_files=lambda key_name: key_name.lower().endswith(select_suffix),
        nodesplitter=wds.split_by_node,
        empty_check=False,
    ).batched(64, collation_fn=None, partial=True)
    # Return only counts from workers, rather than transferring sample payloads to the main process
    dataset = dataset.map(len)
    dataloader = wds.WebLoader(dataset, batch_size=None, num_workers=8)
    size = 0
    for batch_size in dataloader:
        size += batch_size

    size = reduce_across_processes(size, device, op=torch.distributed.ReduceOp.SUM)  # type: ignore

    return size


def prepare_wds_args(
    data_path: str, size: Optional[int], device: torch.device, select_suffix: str | tuple[str, ...] = "cls"
) -> tuple[str, int]:
    if "://" not in data_path:
        if "{" in data_path and "}" in data_path:
            wds_path = data_path

        else:
            # Local path without braces, build brace argument
            wds_path, _ = fs_ops.wds_braces_from_path(Path(data_path))

        if size is None:
            # If size not provided, we scan all tar files
            dataset_size = wds_size(wds_path, device, select_suffix=select_suffix)
        else:
            dataset_size = size

    else:
        # Remote path, we take the string as-is
        # Dataset size and must be provided
        assert size is not None
        wds_path = data_path
        dataset_size = size

    return (wds_path, dataset_size)


def _resolve_wds_info_filename(info_path: str | Path, filename: str) -> str:
    if "://" in filename:
        return filename

    info_path = str(info_path)
    if "://" in info_path:
        return info_path.rsplit("/", 1)[0] + "/" + filename

    return os.path.join(Path(info_path).parent, filename)


def wds_args_from_info(
    info_path: str | Path | Sequence[str | Path], split: Optional[str | Sequence[str]]
) -> tuple[list[str], int]:
    info_paths: list[str | Path]
    if isinstance(info_path, (str, Path)):
        info_paths = [info_path]
    else:
        info_paths = list(info_path)

    if split is None:
        splits = ["training"]
    elif isinstance(split, str):
        splits = [split]
    else:
        splits = list(split)

    if len(splits) == 1:
        splits *= len(info_paths)
    elif len(splits) != len(info_paths):
        raise ValueError(
            "Expected either one WDS split or one split per WDS info file, "
            f"got {len(splits)} splits for {len(info_paths)} info files"
        )

    filenames: list[str] = []
    size = 0
    for current_info_path, current_split in zip(info_paths, splits, strict=True):
        info = fs_ops.read_wds_info(current_info_path)
        split_info = info["splits"][current_split]

        size += split_info["num_samples"]
        filenames.extend(
            _resolve_wds_info_filename(current_info_path, filename) for filename in split_info["filenames"]
        )

    return (filenames, size)
