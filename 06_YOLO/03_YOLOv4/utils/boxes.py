import math

import torch


def xywh2xyxy(x: torch.Tensor) -> torch.Tensor:
    """Convert bouding boxes from (center_x, center_y, width, height)
    to (x_min, y_min, x_max, y_max)

    Args:
        x: Tensor of shape (..., 4) with (cx, cy, w, h).

    Returns:
        Tensor of shape (..., 4) with (xmin, ymin, xmax, ymax).
    """
    xy_min = torch.stack((x[..., 0] - x[..., 2] / 2, x[..., 1] - x[..., 3] / 2), dim=-1)
    xy_max = torch.stack((x[..., 0] + x[..., 2] / 2, x[..., 1] + x[..., 3] / 2), dim=-1)

    return torch.cat((xy_min, xy_max), dim=-1)


def xyxy2xywh(x: torch.Tensor) -> torch.Tensor:
    """Convert bouding boxes from (x_min, y_min, x_max, y_max)
    to (center_x, center_y, width, height)

    Args:
        x: Tensor of shape (..., 4) with (x_min, y_min, x_max, y_max)

    Returns:
        Tensor of shape (..., 4) with (center_x, center_y, width, height)
    """
    cx = (x[..., 0] + x[..., 2]) / 2
    cy = (x[..., 1] + x[..., 3]) / 2
    w = x[..., 2] - x[..., 0]
    h = x[..., 3] - x[..., 1]

    return torch.stack((cx, cy, w, h), dim=-1)


def compute_iou(
    boxes_a: torch.Tensor, boxes_b: torch.Tensor, eps: float = 1e-7
) -> torch.Tensor:
    """Calculate pairwise Intersection over Union (IoU) of two sets of boxes (xyxy-format)

    Args:
        boxes_a: Tensor of shape (A, 4) with shape (xmin, ymin, xmax, ymax).
        boxes_b: Tensor of shape (B, 4) with shape (xmin, ymin, xmax, ymax).
        eps: Small epsilon to avoid devision by zero.

    Returns:
        IoU maxtrix of shape (A, B)
    """
    A = boxes_a.size(0)
    B = boxes_b.size(0)

    # Find the coordinates of the Intersection
    xy_min_inter = torch.max(
        boxes_a[:, :2].unsqueeze(1).expand(A, B, 2),
        boxes_b[:, :2].unsqueeze(0).expand(A, B, 2),
    )

    xy_max_inter = torch.min(
        boxes_a[:, 2:].unsqueeze(1).expand(A, B, 2),
        boxes_b[:, 2:].unsqueeze(0).expand(A, B, 2),
    )

    # Caculate the height and width of the intersection
    # Use clamp to prevent negative values
    inter_w = (xy_max_inter[..., 0] - xy_min_inter[..., 0]).clamp(min=0)
    inter_h = (xy_max_inter[..., 1] - xy_min_inter[..., 1]).clamp(min=0)

    inter_area = inter_w * inter_h

    area_a = (
        ((boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1]))
        .unsqueeze(1)
        .expand(A, B)
    )
    area_b = (
        ((boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1]))
        .unsqueeze(0)
        .expand(A, B)
    )

    return inter_area / (area_a + area_b - inter_area + eps)


def compute_ciou(
    boxes_a: torch.Tensor, boxes_b: torch.Tensor, xywh: bool = True, eps: float = 1e-7
) -> torch.Tensor:
    """Calculate Complete IoU (CIoU) between corresponding boxes.
        CIoU = IoU - ( rho^2 / c^2 + alpha * v ).

        rho^2 = (cx_a - cx_b)^2 + (cy_a - cy_b)^2

        c^2 = (c_x2 - c_x1)^2 + (c_y2 - c_y1)^2 + eps
                c_x1 = min(x1_a, x1_b)
                c_y1 = min(y1_a, y1_b)
                c_x2 = max(x2_a, x2_b)
                c_y2 = max(y2_a, y2_b)

        v = (4 / (pi^2)) * ( arctan(w_b / (h_b + eps)) - arctan(w_a / (h_a + eps)) )^2
        alpha = v / ( (1 - IoU) + v + eps )

    Args:
        boxes_a: Predicted boxes, shape (..., 4).
        boxes_b: Target boxes, shape (..., 4).
        xywh: If True, input boxes are in (cx, cy, w, h) format; otherwise (xmin, ymin, xmax, ymax).
        eps: Small epsilon to prevent division by zero.

    Returns:
        CIoU values of shape (..., 1) oder matching the batch dimensions.
    """

    if xywh:
        xyxy_a = xywh2xyxy(boxes_a)
        xyxy_b = xyxy2xywh(boxes_b)
        xywh_a = boxes_a
        xywh_b = boxes_b
    else:
        xywh_a = xyxy2xywh(boxes_a)
        xywh_b = xyxy2xywh(boxes_b)
        xyxy_a = boxes_a
        xyxy_b = boxes_b

    ious = compute_iou(xyxy_a, xyxy_b)  # (A, B)

    rho_squared = (xywh_a[..., 0].unsqueeze(1) - xywh_b[..., 0].unsqueeze(0)) ** 2 + (
        xywh_a[..., 1].unsqueeze(1) - xywh_b[..., 1].unsqueeze(0)
    ) ** 2

    c_squared = (
        (torch.min(xyxy_a[..., 0].unsqueeze(1), xyxy_b[..., 0].unsqueeze(0))) ** 2
        + torch.max(xyxy_a[..., 1].unsqueeze(1), xyxy_b[..., 1].unsqueeze(0))
        + eps
    )

    v = (4 / (math.pi) ** 2) * (
        torch.atan(xywh_b[..., 2] / (xywh_b[..., 3] + eps))
        - torch.atan(xywh_a[..., 2] / (xywh_a[..., 3] + eps))
    ) ** 2

    with torch.no_grad():
        alpha = v / (1 - ious + v + eps)

    return ious - (rho_squared / c_squared + alpha * v)
