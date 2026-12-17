"""
YOLO v4, adapted from
https://github.com/Tianxiaomo/pytorch-YOLOv4

Paper "YOLOv4: Optimal Speed and Accuracy of Object Detection", https://arxiv.org/abs/2004.10934
"""

# Reference license: Apache-2.0

from functools import partial
from typing import Any
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import Conv2dNormActivation
from torchvision.ops import boxes as box_ops

from birder.model_registry import registry
from birder.net.base import DetectorBackbone
from birder.net.detection._yolo_anchors import resolve_anchor_groups
from birder.net.detection.base import DetectionBaseNet
from birder.net.detection.base import clip_boxes_to_image
from birder.net.detection.base import upcast_reduced_precision
from birder.net.detection.yolo_v3 import YOLOAnchorGenerator
from birder.net.detection.yolo_v3 import YOLOHead

# Scale factors per detection scale to eliminate grid sensitivity
DEFAULT_SCALE_XY = [1.2, 1.1, 1.05]  # [small, medium, large]


def decode_predictions(
    predictions: torch.Tensor,
    anchors: torch.Tensor,
    grid: torch.Tensor,
    strides: torch.Tensor,
    num_classes: int,
    scale_xy: float,
) -> torch.Tensor:
    """
    Decode YOLO predictions to bounding boxes.

    Parameters
    ----------
    predictions
        Raw predictions from network (N, num_anchors * (5 + num_classes), H, W).
    anchors
        Anchor boxes for this scale (num_anchors, 2).
    grid
        Grid coordinates (H, W, 2).
    strides
        Strides tensor [stride_h, stride_w].
    num_classes
        Number of classes.
    scale_xy
        Scale factor for grid sensitivity elimination.

    Returns
    -------
    Decoded predictions (N, H*W*num_anchors, 5 + num_classes).
    """

    N, _, H, W = predictions.size()
    num_anchors = anchors.size(0)
    stride_h = strides[0]
    stride_w = strides[1]

    # Upcast reduced precision while changing the layout, to copy the predictions only once
    dtype = torch.promote_types(predictions.dtype, torch.float32)
    predictions = predictions.view(N, num_anchors, 5 + num_classes, H, W).permute(0, 3, 4, 1, 2)
    predictions = predictions.to(dtype=dtype, memory_format=torch.contiguous_format).contiguous()

    # Decode center coordinates with scale factor
    pred_xy_raw = torch.sigmoid(predictions[..., :2])
    pred_xy = pred_xy_raw * scale_xy - (scale_xy - 1) / 2

    pred_wh = predictions[..., 2:4]
    pred_conf = predictions[..., 4:5]
    pred_cls = predictions[..., 5:]

    # Add grid offset and scale to pixel coordinates
    grid_expanded = grid.unsqueeze(2)  # (H, W, 1, 2)
    stride_tensor = torch.stack([stride_w, stride_h])
    pred_xy = (pred_xy + grid_expanded) * stride_tensor

    # Scale width/height by anchors
    anchors_expanded = anchors.view(1, 1, num_anchors, 2)
    pred_wh = torch.exp(pred_wh) * anchors_expanded

    # Convert to x1, y1, x2, y2 format
    pred_x1y1 = pred_xy - pred_wh / 2
    pred_x2y2 = pred_xy + pred_wh / 2
    pred_boxes = torch.concat([pred_x1y1, pred_x2y2], dim=-1)

    # Apply sigmoid to confidence and class predictions
    pred_conf = torch.sigmoid(pred_conf)
    pred_cls = torch.sigmoid(pred_cls)

    # Reshape to (N, H*W*num_anchors, ...)
    pred_boxes = pred_boxes.view(N, -1, 4)
    pred_conf = pred_conf.view(N, -1, 1)
    pred_cls = pred_cls.view(N, -1, num_classes)

    return torch.concat([pred_boxes, pred_conf, pred_cls], dim=-1)


def compute_ciou_loss(pred_boxes: torch.Tensor, target_boxes: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Compute Complete IoU (CIoU) loss.

    CIoU = IoU - (distance**2 / c**2) - alpha * v
    where v measures aspect ratio consistency and c is diagonal of enclosing box.

    Parameters
    ----------
    pred_boxes
        Predicted boxes in [x1, y1, x2, y2] format.
    target_boxes
        Target boxes in [x1, y1, x2, y2] format.
    eps
        Small epsilon for numerical stability.

    Returns
    -------
    CIoU loss (1 - CIoU) for each box pair, shape (N,).
    """

    # Extract coordinates
    pred_x1, pred_y1, pred_x2, pred_y2 = pred_boxes.unbind(dim=-1)
    target_x1, target_y1, target_x2, target_y2 = target_boxes.unbind(dim=-1)

    # Calculate box dimensions (clamped for stability)
    pred_w = torch.clamp(pred_x2 - pred_x1, min=eps)
    pred_h = torch.clamp(pred_y2 - pred_y1, min=eps)
    target_w = torch.clamp(target_x2 - target_x1, min=eps)
    target_h = torch.clamp(target_y2 - target_y1, min=eps)

    # Calculate areas
    pred_area = pred_w * pred_h
    target_area = target_w * target_h

    # Calculate intersection
    inter_x1 = torch.max(pred_x1, target_x1)
    inter_y1 = torch.max(pred_y1, target_y1)
    inter_x2 = torch.min(pred_x2, target_x2)
    inter_y2 = torch.min(pred_y2, target_y2)

    inter_w = torch.clamp(inter_x2 - inter_x1, min=0)
    inter_h = torch.clamp(inter_y2 - inter_y1, min=0)
    inter_area = inter_w * inter_h

    # Calculate IoU
    union_area = pred_area + target_area - inter_area
    iou = inter_area / (union_area + eps)

    # Calculate center coordinates
    pred_cx = (pred_x1 + pred_x2) / 2
    pred_cy = (pred_y1 + pred_y2) / 2
    target_cx = (target_x1 + target_x2) / 2
    target_cy = (target_y1 + target_y2) / 2

    # Calculate squared distance between centers
    center_dist_sq = (pred_cx - target_cx) ** 2 + (pred_cy - target_cy) ** 2

    # Calculate smallest enclosing box
    enclose_x1 = torch.min(pred_x1, target_x1)
    enclose_y1 = torch.min(pred_y1, target_y1)
    enclose_x2 = torch.max(pred_x2, target_x2)
    enclose_y2 = torch.max(pred_y2, target_y2)

    # Calculate squared diagonal of enclosing box
    enclose_w = torch.clamp(enclose_x2 - enclose_x1, min=eps)
    enclose_h = torch.clamp(enclose_y2 - enclose_y1, min=eps)
    enclose_diag_sq = enclose_w**2 + enclose_h**2

    # Calculate aspect ratio consistency term
    v = (4 / (torch.pi**2)) * torch.pow(torch.atan(target_w / target_h) - torch.atan(pred_w / pred_h), 2)

    with torch.no_grad():
        alpha = v / (1 - iou + v + eps)

    # CIoU = IoU - distance_penalty - aspect_ratio_penalty
    ciou = iou - (center_dist_sq / (enclose_diag_sq + eps)) - alpha * v

    return 1 - ciou


class SPPBlock(nn.Module):
    """
    Spatial Pyramid Pooling block.
    Concatenates max-pooled features at multiple scales.
    """

    def __init__(self, kernel_sizes: tuple[int, ...]) -> None:
        super().__init__()
        self.pools = nn.ModuleList(
            [nn.MaxPool2d(kernel_size=(k, k), stride=(1, 1), padding=(k // 2, k // 2)) for k in kernel_sizes]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [x] + [pool(x) for pool in self.pools]
        return torch.concat(features, dim=1)


class YOLONeckBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_layers: int) -> None:
        super().__init__()
        assert num_layers % 2 == 1

        layers = []
        prev_channels = in_channels
        for i in range(num_layers):
            if i % 2 == 0:
                layers.append(
                    Conv2dNormActivation(
                        prev_channels,
                        out_channels,
                        kernel_size=(1, 1),
                        stride=(1, 1),
                        padding=(0, 0),
                        activation_layer=partial(nn.LeakyReLU, negative_slope=0.1),
                    )
                )
                prev_channels = out_channels
            else:
                layers.append(
                    Conv2dNormActivation(
                        prev_channels,
                        out_channels * 2,
                        kernel_size=(3, 3),
                        stride=(1, 1),
                        padding=(1, 1),
                        activation_layer=partial(nn.LeakyReLU, negative_slope=0.1),
                    )
                )
                prev_channels = out_channels * 2

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class YOLONeck(nn.Module):
    """
    Path Aggregation Network (PAN) neck.
    Combines FPN (top-down) with bottom-up path augmentation.
    """

    def __init__(self, in_channels: list[int]) -> None:
        super().__init__()
        c3, c4, c5 = in_channels

        # Top-down pathway (FPN-like) with SPP
        self.p5_pre_spp = YOLONeckBlock(c5, c5 // 2, num_layers=3)
        self.spp = SPPBlock(kernel_sizes=(5, 9, 13))
        self.p5_post_spp = YOLONeckBlock(c5 * 2, c5 // 2, num_layers=3)

        self.p5_to_p4 = Conv2dNormActivation(
            c5 // 2,
            c4 // 2,
            kernel_size=(1, 1),
            stride=(1, 1),
            padding=(0, 0),
            activation_layer=partial(nn.LeakyReLU, negative_slope=0.1),
        )
        self.p4_reduce = Conv2dNormActivation(
            c4,
            c4 // 2,
            kernel_size=(1, 1),
            stride=(1, 1),
            padding=(0, 0),
            activation_layer=partial(nn.LeakyReLU, negative_slope=0.1),
        )
        self.p4_block = YOLONeckBlock(c4, c4 // 2, num_layers=5)
        self.p4_to_p3 = Conv2dNormActivation(
            c4 // 2,
            c3 // 2,
            kernel_size=(1, 1),
            stride=(1, 1),
            padding=(0, 0),
            activation_layer=partial(nn.LeakyReLU, negative_slope=0.1),
        )
        self.p3_reduce = Conv2dNormActivation(
            c3,
            c3 // 2,
            kernel_size=(1, 1),
            stride=(1, 1),
            padding=(0, 0),
            activation_layer=partial(nn.LeakyReLU, negative_slope=0.1),
        )
        self.p3_block = YOLONeckBlock(c3, c3 // 2, num_layers=5)

        # Bottom-up pathway (PAN augmentation)
        self.p3_out = Conv2dNormActivation(
            c3 // 2,
            c3,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            activation_layer=partial(nn.LeakyReLU, negative_slope=0.1),
        )
        self.downsample_p3 = Conv2dNormActivation(
            c3 // 2,
            c4 // 2,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            activation_layer=partial(nn.LeakyReLU, negative_slope=0.1),
        )
        self.n4_block = YOLONeckBlock(c4, c4 // 2, num_layers=5)
        self.n4_out = Conv2dNormActivation(
            c4 // 2,
            c4,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            activation_layer=partial(nn.LeakyReLU, negative_slope=0.1),
        )
        self.downsample_n4 = Conv2dNormActivation(
            c4 // 2,
            c5 // 2,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            activation_layer=partial(nn.LeakyReLU, negative_slope=0.1),
        )
        self.n5_block = YOLONeckBlock(c5, c5 // 2, num_layers=5)
        self.n5_out = Conv2dNormActivation(
            c5 // 2,
            c5,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            activation_layer=partial(nn.LeakyReLU, negative_slope=0.1),
        )

        self.out_channels = [c3, c4, c5]

    def forward(self, feature_list: list[torch.Tensor]) -> list[torch.Tensor]:
        c3, c4, c5 = feature_list[-3:]

        # Top-down pathway with SPP
        p5 = self.p5_pre_spp(c5)
        p5 = self.spp(p5)
        p5 = self.p5_post_spp(p5)

        p5_up = F.interpolate(self.p5_to_p4(p5), size=c4.shape[-2:], mode="nearest")
        p4_cat = torch.concat([self.p4_reduce(c4), p5_up], dim=1)
        p4 = self.p4_block(p4_cat)

        p4_up = F.interpolate(self.p4_to_p3(p4), size=c3.shape[-2:], mode="nearest")
        p3_cat = torch.concat([self.p3_reduce(c3), p4_up], dim=1)
        p3 = self.p3_block(p3_cat)

        # Bottom-up pathway (PAN)
        n3_out = self.p3_out(p3)

        n4_cat = torch.concat([self.downsample_p3(p3), p4], dim=1)
        n4 = self.n4_block(n4_cat)
        n4_out = self.n4_out(n4)

        n5_cat = torch.concat([self.downsample_n4(n4), p5], dim=1)
        n5 = self.n5_block(n5_cat)
        n5_out = self.n5_out(n5)

        return [n3_out, n4_out, n5_out]


class YOLO_v4(DetectionBaseNet):
    default_size = (608, 608)

    def __init__(
        self,
        num_classes: int,
        backbone: DetectorBackbone,
        *,
        config: Optional[dict[str, Any]] = None,
        size: Optional[tuple[int, int]] = None,
        export_mode: bool = False,
    ) -> None:
        super().__init__(num_classes, backbone, config=config, size=size, export_mode=export_mode)
        assert self.config is not None, "must set config"

        self.num_classes = self.num_classes - 1

        score_thresh = 0.05
        nms_thresh = 0.45
        detections_per_img = 300
        ignore_thresh = 0.7
        iou_thresh = 0.213
        noobj_coeff = 1.0
        coord_coeff = 0.07  # iou_normalizer
        obj_coeff = 1.0
        cls_coeff = 1.0
        label_smoothing = 0.1
        anchor_spec = self.config["anchors"]

        self.ignore_thresh = ignore_thresh
        self.iou_thresh = iou_thresh
        self.noobj_coeff = noobj_coeff
        self.coord_coeff = coord_coeff
        self.obj_coeff = obj_coeff
        self.cls_coeff = cls_coeff
        self.scale_xy = DEFAULT_SCALE_XY
        self.score_thresh = score_thresh
        self.nms_thresh = nms_thresh
        self.detections_per_img = detections_per_img

        self.backbone.return_channels = self.backbone.return_channels[-3:]
        self.backbone.return_stages = self.backbone.return_stages[-3:]

        self.label_smoothing = label_smoothing
        self.smooth_positive = 1.0 - self.label_smoothing
        self.smooth_negative = self.label_smoothing / self.num_classes

        self.neck = YOLONeck(self.backbone.return_channels)

        anchors = resolve_anchor_groups(
            anchor_spec, anchor_format="pixels", model_size=self.size, model_strides=(8, 16, 32)
        )
        self.anchor_generator = YOLOAnchorGenerator(anchors)
        num_anchors = self.anchor_generator.num_anchors_per_location()
        self.head = YOLOHead(self.neck.out_channels, num_anchors, self.num_classes)

        if self.export_mode is False:
            self.forward = torch.compiler.disable(recursive=False)(self.forward)  # type: ignore[method-assign]

    def reset_classifier(self, num_classes: int) -> None:
        self.num_classes = num_classes
        self.smooth_negative = self.label_smoothing / self.num_classes
        num_anchors = self.anchor_generator.num_anchors_per_location()
        self.head = YOLOHead(self.neck.out_channels, num_anchors, self.num_classes)

    def adjust_size(self, new_size: tuple[int, int], adjust_anchors: bool = False) -> None:
        if new_size == self.size:
            return

        old_size = self.size
        super().adjust_size(new_size)

        if adjust_anchors is True:
            self.anchor_generator.scale_anchors(old_size, new_size)

    def freeze(self, freeze_classifier: bool = True) -> None:
        for param in self.parameters():
            param.requires_grad_(False)

        if freeze_classifier is False:
            for param in self.head.parameters():
                param.requires_grad_(True)

    def _compute_anchor_iou(self, box_wh: torch.Tensor, anchor_wh: torch.Tensor) -> torch.Tensor:
        """
        Compute IoU between boxes and anchors using only width/height (centered at origin).

        Parameters
        ----------
        box_wh
            Box dimensions (num_boxes, 2).
        anchor_wh
            Anchor dimensions (num_anchors, 2).

        Returns
        -------
        IoU matrix (num_boxes, num_anchors).
        """

        inter_w = torch.min(box_wh[:, None, 0], anchor_wh[None, :, 0])
        inter_h = torch.min(box_wh[:, None, 1], anchor_wh[None, :, 1])
        inter_area = inter_w * inter_h
        box_area = box_wh[:, 0] * box_wh[:, 1]
        anchor_area = anchor_wh[:, 0] * anchor_wh[:, 1]
        iou = inter_area / (box_area[:, None] + anchor_area[None, :] - inter_area + 1e-7)

        return iou

    def _prepare_predictions_for_ignore(
        self, prediction: torch.Tensor, anchors: torch.Tensor, strides: torch.Tensor, scale_xy: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Decode prediction boxes and class-confidence summaries for ignore-mask computation

        Returns
        -------
        Boxes in [x1, y1, x2, y2] format with shape (N, num_anchors, H, W, 4),
        and max class score per prediction with shape (N, num_anchors, H, W).
        """

        N, _, H, W = prediction.size()
        num_anchors = anchors.size(0)
        stride_h = strides[0]
        stride_w = strides[1]

        prediction = prediction.view(N, num_anchors, 5 + self.num_classes, H, W)
        prediction = prediction.permute(0, 1, 3, 4, 2)
        pred_coords = upcast_reduced_precision(prediction[..., :4])

        grid_y, grid_x = torch.meshgrid(
            torch.arange(H, device=pred_coords.device, dtype=pred_coords.dtype),
            torch.arange(W, device=pred_coords.device, dtype=pred_coords.dtype),
            indexing="ij",
        )

        pred_xy = torch.sigmoid(pred_coords[..., :2]) * scale_xy - (scale_xy - 1) / 2
        pred_x = (pred_xy[..., 0] + grid_x.view(1, 1, H, W)) * stride_w
        pred_y = (pred_xy[..., 1] + grid_y.view(1, 1, H, W)) * stride_h

        anchor_w = anchors[:, 0].view(1, num_anchors, 1, 1)
        anchor_h = anchors[:, 1].view(1, num_anchors, 1, 1)
        pred_w = torch.exp(pred_coords[..., 2]) * anchor_w
        pred_h = torch.exp(pred_coords[..., 3]) * anchor_h

        pred_boxes = torch.stack(
            [pred_x - pred_w / 2, pred_y - pred_h / 2, pred_x + pred_w / 2, pred_y + pred_h / 2], dim=-1
        )
        max_class_scores = torch.sigmoid(prediction[..., 5:].amax(dim=-1))

        return (pred_boxes, max_class_scores)

    def _build_targets(
        self,
        predictions: list[torch.Tensor],
        targets: list[dict[str, torch.Tensor]],
        anchors: list[torch.Tensor],
        strides: list[torch.Tensor],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """
        Build targets for YOLO loss computation

        Each ground truth box is assigned to its global best-matching anchor,
        and additional anchors with IoU above 'iou_thresh' are also assigned as positives.

        Returns target tensors, object masks, no-object masks, bounding-box assignment
        indices and bounding-box targets for each scale.
        """

        device = predictions[0].device
        dtype = predictions[0].dtype
        box_dtype = torch.promote_types(dtype, torch.float32)  # Half precision rounds the box targets
        batch_size = predictions[0].size(0)
        num_scales = len(predictions)

        # Build flat list of all anchors with their scale indices
        all_anchors = torch.concat(anchors, dim=0)
        anchors_per_scale = self.anchor_generator.num_anchors_per_location()
        cumsum_anchors = torch.tensor([0] + anchors_per_scale, device=device).cumsum(0)

        # Get grid sizes and strides for each scale
        grid_sizes: list[tuple[int, int]] = []
        stride_tensors: list[torch.Tensor] = []
        for scale_idx in range(num_scales):
            _, _, H, W = predictions[scale_idx].size()
            grid_sizes.append((H, W))
            stride_tensors.append(strides[scale_idx])

        # Decode current predictions once per scale so ignore masks reflect model outputs
        with torch.no_grad():
            decoded_ignore_inputs = [
                self._prepare_predictions_for_ignore(
                    predictions[scale_idx], anchors[scale_idx], strides[scale_idx], self.scale_xy[scale_idx]
                )
                for scale_idx in range(num_scales)
            ]

        # Initialize targets and masks for each scale
        target_tensors: list[torch.Tensor] = []
        obj_masks: list[torch.Tensor] = []
        noobj_masks: list[torch.Tensor] = []
        bbox_assignment_index_chunks: list[list[torch.Tensor]] = [[] for _ in range(num_scales)]
        bbox_assignment_target_chunks: list[list[torch.Tensor]] = [[] for _ in range(num_scales)]
        for scale_idx in range(num_scales):
            H, W = grid_sizes[scale_idx]
            num_anchors_scale = anchors_per_scale[scale_idx]
            target_tensors.append(
                torch.zeros((batch_size, num_anchors_scale, H, W, 5 + self.num_classes), device=device, dtype=dtype)
            )
            obj_masks.append(torch.zeros((batch_size, num_anchors_scale, H, W), device=device, dtype=torch.bool))
            noobj_masks.append(torch.ones((batch_size, num_anchors_scale, H, W), device=device, dtype=torch.bool))

        # Process each image in the batch
        for batch_idx, target_per_image in enumerate(targets):
            boxes = target_per_image["boxes"]
            labels = target_per_image["labels"] - 1  # Remove background offset
            num_boxes = boxes.size(0)

            if num_boxes == 0:
                continue

            # Compute box dimensions and centers
            box_wh = boxes[:, 2:] - boxes[:, :2]
            box_centers = (boxes[:, :2] + boxes[:, 2:]) / 2

            # Compute IoU with all anchors and keep the best anchor plus any extra
            # anchors above the positive-assignment threshold
            iou_with_all_anchors = self._compute_anchor_iou(box_wh, all_anchors)
            best_anchor_global = iou_with_all_anchors.argmax(dim=1)
            positive_anchor_mask = iou_with_all_anchors > self.iou_thresh
            positive_anchor_mask.scatter_(1, best_anchor_global.unsqueeze(1), True)
            positive_anchor_indices = torch.nonzero(positive_anchor_mask, as_tuple=False)

            for scale_idx in range(num_scales):
                scale_start = cumsum_anchors[scale_idx]
                scale_end = cumsum_anchors[scale_idx + 1]
                mask = (positive_anchor_indices[:, 1] >= scale_start) & (positive_anchor_indices[:, 1] < scale_end)
                if not mask.any():
                    continue

                H, W = grid_sizes[scale_idx]
                stride_h, stride_w = stride_tensors[scale_idx][0], stride_tensors[scale_idx][1]
                anchors_scale = anchors[scale_idx]

                assigned = positive_anchor_indices[mask]
                box_indices = assigned[:, 0]
                scale_local_anchors = assigned[:, 1] - scale_start

                scale_box_wh = box_wh[box_indices]
                scale_box_centers = box_centers[box_indices]
                scale_labels = labels[box_indices]

                # Compute grid coordinates
                grid_x = scale_box_centers[:, 0] / stride_w
                grid_y = scale_box_centers[:, 1] / stride_h
                gi = grid_x.long().clamp(0, W - 1)
                gj = grid_y.long().clamp(0, H - 1)

                # Target offsets (relative to grid cell)
                tx = (grid_x - gi.float()).to(box_dtype)
                ty = (grid_y - gj.float()).to(box_dtype)

                # Target width/height (log-space relative to anchor)
                anchor_wh = anchors_scale[scale_local_anchors]
                tw = torch.log(scale_box_wh[:, 0] / anchor_wh[:, 0] + 1e-7).to(box_dtype)
                th = torch.log(scale_box_wh[:, 1] / anchor_wh[:, 1] + 1e-7).to(box_dtype)

                num_assignments = assigned.size(0)
                batch_indices = torch.full((num_assignments,), batch_idx, device=device, dtype=torch.long)
                bbox_assignment_index_chunks[scale_idx].append(
                    torch.stack((batch_indices, scale_local_anchors, gj, gi), dim=1)
                )
                bbox_assignment_target_chunks[scale_idx].append(torch.stack((tx, ty, tw, th), dim=1))

                # Darknet keeps every box assignment for regression while aggregating
                # objectness and class targets at the prediction-slot level
                target_tensors[scale_idx][batch_indices, scale_local_anchors, gj, gi, 4] = 1.0
                target_tensors[scale_idx][batch_indices, scale_local_anchors, gj, gi, 5 + scale_labels.long()] = 1.0
                obj_masks[scale_idx][batch_indices, scale_local_anchors, gj, gi] = True
                noobj_masks[scale_idx][batch_indices, scale_local_anchors, gj, gi] = False

            # Compute ignore mask: anchors with IoU > ignore_thresh should not contribute to noobj_loss
            for scale_idx in range(num_scales):
                H, W = grid_sizes[scale_idx]
                num_anchors_scale = anchors_per_scale[scale_idx]

                # Compute IoU for all anchors
                pred_boxes, max_class_scores = decoded_ignore_inputs[scale_idx]
                pred_boxes = pred_boxes[batch_idx]
                iou = box_ops.box_iou(pred_boxes.view(-1, 4), boxes)
                max_iou = iou.max(dim=1)[0].view(num_anchors_scale, H, W)
                max_class_score = max_class_scores[batch_idx]

                # A prediction is ignored only when it overlaps a target
                # strongly and predicts any class with score > 0.25
                ignore_mask = (
                    (max_iou > self.ignore_thresh) & (max_class_score > 0.25) & ~obj_masks[scale_idx][batch_idx]
                )
                noobj_masks[scale_idx][batch_idx] = noobj_masks[scale_idx][batch_idx] & ~ignore_mask

        bbox_assignment_indices: list[torch.Tensor] = []
        bbox_assignment_targets: list[torch.Tensor] = []
        for index_chunks, target_chunks in zip(bbox_assignment_index_chunks, bbox_assignment_target_chunks):
            if len(index_chunks) > 0:
                bbox_assignment_indices.append(torch.concat(index_chunks, dim=0))
                bbox_assignment_targets.append(torch.concat(target_chunks, dim=0))
            else:
                bbox_assignment_indices.append(torch.empty((0, 4), dtype=torch.long, device=device))
                bbox_assignment_targets.append(torch.empty((0, 4), dtype=box_dtype, device=device))

        return (target_tensors, obj_masks, noobj_masks, bbox_assignment_indices, bbox_assignment_targets)

    @torch.jit.unused  # type: ignore[untyped-decorator]
    @torch.compiler.disable()  # type: ignore[untyped-decorator]
    def compute_loss(
        self,
        predictions: list[torch.Tensor],
        targets: list[dict[str, torch.Tensor]],
        anchors: list[torch.Tensor],
        strides: list[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        target_tensors, obj_masks, noobj_masks, bbox_assignment_indices, bbox_assignment_targets = self._build_targets(
            predictions, targets, anchors, strides
        )

        device = predictions[0].device
        anchors_per_scale = self.anchor_generator.num_anchors_per_location()
        coord_loss = torch.tensor(0.0, device=device)
        obj_loss = torch.tensor(0.0, device=device)
        noobj_loss = torch.tensor(0.0, device=device)
        cls_loss = torch.tensor(0.0, device=device)

        num_obj = 0
        for scale_idx, pred in enumerate(predictions):
            N, _, H, W = pred.size()
            num_anchors_scale = anchors_per_scale[scale_idx]
            stride_h = strides[scale_idx][0]
            stride_w = strides[scale_idx][1]
            scale_xy = self.scale_xy[scale_idx]

            pred = pred.view(N, num_anchors_scale, 5 + self.num_classes, H, W)
            pred = pred.permute(0, 1, 3, 4, 2).contiguous()

            target = target_tensors[scale_idx]
            obj_mask = obj_masks[scale_idx]
            noobj_mask = noobj_masks[scale_idx]
            assignment_indices = bbox_assignment_indices[scale_idx]
            assignment_targets = bbox_assignment_targets[scale_idx]

            if assignment_indices.numel() > 0:
                pred_assigned = pred[
                    assignment_indices[:, 0],
                    assignment_indices[:, 1],
                    assignment_indices[:, 2],
                    assignment_indices[:, 3],
                ]

                # Get grid coordinates
                grid_y = assignment_indices[:, 2].float()
                grid_x = assignment_indices[:, 3].float()

                # Decode predictions to pixel coordinates with scale factor
                pred_coords = upcast_reduced_precision(pred_assigned[:, :4])
                pred_xy_scaled = torch.sigmoid(pred_coords[:, :2]) * scale_xy - (scale_xy - 1) / 2
                p_x = (pred_xy_scaled[:, 0] + grid_x) * stride_w
                p_y = (pred_xy_scaled[:, 1] + grid_y) * stride_h

                # Width/Height decoding (anchors are in pixel units)
                anchors_scale = anchors[scale_idx].to(device)
                anchor_w = anchors_scale[assignment_indices[:, 1], 0]
                anchor_h = anchors_scale[assignment_indices[:, 1], 1]
                p_w = torch.exp(pred_coords[:, 2]) * anchor_w
                p_h = torch.exp(pred_coords[:, 3]) * anchor_h

                # Decode targets to pixel coordinates
                t_tx = assignment_targets[:, 0]
                t_ty = assignment_targets[:, 1]
                t_tw = assignment_targets[:, 2]
                t_th = assignment_targets[:, 3]
                t_x = (t_tx + grid_x) * stride_w
                t_y = (t_ty + grid_y) * stride_h
                t_w = torch.exp(t_tw) * anchor_w
                t_h = torch.exp(t_th) * anchor_h
                image_h = H * stride_h.float()
                image_w = W * stride_w.float()

                # Convert center-wh to x1y1x2y2
                pred_boxes = torch.stack([p_x - p_w / 2, p_y - p_h / 2, p_x + p_w / 2, p_y + p_h / 2], dim=1)
                target_boxes = torch.stack([t_x - t_w / 2, t_y - t_h / 2, t_x + t_w / 2, t_y + t_h / 2], dim=1)

                # Repeated indices intentionally accumulate regression gradients
                # Full YOLOv4 averages collided deltas by its number of positive classes
                ciou = compute_ciou_loss(pred_boxes, target_boxes)
                if self.iou_thresh < 1.0:
                    slot_class_counts = (
                        target[..., 5:]
                        .sum(dim=-1)[
                            assignment_indices[:, 0],
                            assignment_indices[:, 1],
                            assignment_indices[:, 2],
                            assignment_indices[:, 3],
                        ]
                        .clamp(min=1)
                    )
                    ciou = ciou / slot_class_counts

                box_loss_scale = 2.0 - (t_w * t_h) / (image_w * image_h)
                coord_loss = coord_loss + (ciou * box_loss_scale).sum()

            if obj_mask.any():
                # Objectness loss
                obj_loss = obj_loss + F.binary_cross_entropy_with_logits(
                    pred[..., 4][obj_mask], target[..., 4][obj_mask], reduction="sum"
                )

                # Classification loss
                cls_targets = target[..., 5:][obj_mask]
                cls_targets_smooth = cls_targets * (self.smooth_positive - self.smooth_negative) + self.smooth_negative
                cls_loss = cls_loss + F.binary_cross_entropy_with_logits(
                    pred[..., 5:][obj_mask], cls_targets_smooth, reduction="sum"
                )

                num_obj += obj_mask.sum().item()

            # No-object loss: BCE with logits against zeros simplifies to softplus
            noobj_loss = noobj_loss + F.softplus(pred[..., 4][noobj_mask]).sum()

        # Normalize by number of positive samples (average per object)
        num_obj = max(1, num_obj)
        coord_loss = self.coord_coeff * coord_loss / num_obj
        obj_loss = self.obj_coeff * obj_loss / num_obj
        cls_loss = self.cls_coeff * cls_loss / num_obj
        noobj_loss = self.noobj_coeff * noobj_loss / num_obj

        return {
            "bbox_regression": coord_loss,
            "objectness": obj_loss + noobj_loss,
            "classification": cls_loss,
        }

    def postprocess_detections(
        self,
        decoded_predictions: torch.Tensor,
        image_sizes: torch.Tensor,
    ) -> list[dict[str, torch.Tensor]]:
        batch_size = decoded_predictions.size(0)
        detections: list[dict[str, torch.Tensor]] = []

        for idx in range(batch_size):
            pred = decoded_predictions[idx]  # (num_predictions, 5 + num_classes)
            boxes = pred[:, :4]
            objectness = pred[:, 4]
            class_scores = pred[:, 5:]

            # Keep per-class detections
            scores = objectness.unsqueeze(-1) * class_scores
            keep = scores > self.score_thresh
            box_indices, class_indices = torch.where(keep)
            boxes = boxes[box_indices]
            scores = scores[box_indices, class_indices]
            labels = class_indices + 1  # Add background offset

            # Clip boxes to image
            image_shape = image_sizes[idx]
            boxes = clip_boxes_to_image(boxes, image_shape)

            # Remove small boxes
            keep = box_ops.remove_small_boxes(boxes, min_size=1.0)
            boxes = boxes[keep]
            scores = scores[keep]
            labels = labels[keep]

            if self.export_mode is False:
                # Non-maximum suppression
                keep = box_ops.batched_nms(boxes, scores, labels, self.nms_thresh)
                keep = keep[: self.detections_per_img]

                detections.append(
                    {
                        "boxes": boxes[keep],
                        "scores": scores[keep],
                        "labels": labels[keep],
                    }
                )
            else:
                detections.append(
                    {
                        "boxes": boxes,
                        "scores": scores,
                        "labels": labels,
                    }
                )

        return detections

    def forward_net(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        features = self.backbone.detection_features(x)
        feature_list = list(features.values())
        neck_features = self.neck(feature_list)
        predictions = self.head(neck_features)

        return (neck_features, predictions)

    def forward(
        self,
        x: torch.Tensor,
        targets: Optional[list[dict[str, torch.Tensor]]] = None,
        masks: Optional[torch.Tensor] = None,
        image_sizes: Optional[list[tuple[int, int]]] = None,
    ) -> tuple[list[dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
        self._input_check(targets)
        images = self._to_img_list(x, image_sizes)

        neck_features, predictions = self.forward_net(x)
        anchors, grids, strides = self.anchor_generator(images, neck_features)

        losses: dict[str, torch.Tensor] = {}
        detections: list[dict[str, torch.Tensor]] = []
        if self.training is True:
            assert targets is not None, "targets should not be none when in training mode"
            losses = self.compute_loss(predictions, targets, anchors, strides)

        else:
            all_decoded: list[torch.Tensor] = []
            for scale_idx, pred in enumerate(predictions):
                decoded = decode_predictions(
                    pred,
                    anchors[scale_idx],
                    grids[scale_idx],
                    strides[scale_idx],
                    self.num_classes,
                    self.scale_xy[scale_idx],
                )
                all_decoded.append(decoded)

            decoded_predictions = torch.concat(all_decoded, dim=1)
            detections = self.postprocess_detections(decoded_predictions, images.image_sizes)

        return (detections, losses)


registry.register_model_config("yolo_v4", YOLO_v4, config={"anchors": "yolo_v4"})
