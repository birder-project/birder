from collections.abc import Callable
from typing import Any

from torch.utils.data import default_collate


class MixupCutmixCollator:
    """
    Collate a classification batch and apply a batch-level transform such as Mixup or CutMix
    """

    def __init__(self, transform: Callable[..., Any]) -> None:
        self.transform = transform

    def __call__(self, batch: Any) -> Any:
        return self.transform(*default_collate(batch))
