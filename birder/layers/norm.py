from torch import nn


class NormBase(nn.Module):  # pylint: disable=abstract-method
    """
    Base class for normalization layers that do not derive from a PyTorch normalization class

    Training code identifies normalization layers (e.g., for --norm-wd) by checking against the PyTorch
    normalization classes. Normalization layers implemented directly on nn.Module are not detected
    by that check, so they should inherit from this class instead.
    """
