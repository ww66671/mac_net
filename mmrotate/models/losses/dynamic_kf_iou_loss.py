# Copyright (c) SJTU. All rights reserved.
import torch
from mmdet.models.losses.utils import weighted_loss
from torch import nn

from ..builder import ROTATED_LOSSES


def xy_wh_r_2_xy_sigma(xywhr):
    """Convert oriented bounding box to 2-D Gaussian distribution.

    Args:
        xywhr (torch.Tensor): rbboxes with shape (N, 5).

    Returns:
        xy (torch.Tensor): center point of 2-D Gaussian distribution
            with shape (N, 2).
        sigma (torch.Tensor): covariance matrix of 2-D Gaussian distribution
            with shape (N, 2, 2).
    """
    _shape = xywhr.shape
    assert _shape[-1] == 5
    xy = xywhr[..., :2]
    wh = xywhr[..., 2:4].clamp(min=1e-7, max=1e7).reshape(-1, 2)
    r = xywhr[..., 4]
    cos_r = torch.cos(r)
    sin_r = torch.sin(r)
    R = torch.stack((cos_r, -sin_r, sin_r, cos_r), dim=-1).reshape(-1, 2, 2)
    S = 0.5 * torch.diag_embed(wh)

    sigma = R.bmm(S.square()).bmm(R.permute(0, 2,
                                            1)).reshape(_shape[:-1] + (2, 2))

    return xy, sigma


# 批次内平滑（滑动平均）
def smooth_batch_weights(weights, alpha=0.1):
    """批次内权重平滑（滑动平均）"""
    smoothed_weights = torch.zeros_like(weights)
    smoothed_weights[0] = weights[0]

    for i in range(1, len(weights)):
        smoothed_weights[i] = alpha * weights[i] + (1 - alpha) * smoothed_weights[i - 1]

    return smoothed_weights

def size_weighting(area, method="sqrt", alpha=1.0, beta=1.0, eps=1):
    """
    Generate weights based on the size of objects.

    Args:
        area (torch.Tensor): Area of the bounding boxes.
        method (str): Weighting method. Options: ["sqrt", "log", "piecewise", "sigmoid"].
        alpha (float): Scaling factor for sigmoid or piecewise.
        beta (float): Center control for sigmoid.
        eps (float): Small constant to prevent division by zero.

    Returns:
        weights (torch.Tensor): Calculated weights.
    """
    if method == "sqrt":
        weights = 1.0 / torch.sqrt(area + eps)
    elif method == "log":
        weights = 1.0 / torch.log(area + eps + 1)
    elif method == "sigmoid":
        weights = 1.0 / (1 + torch.exp(alpha * (area - beta)))
    elif method == "piecewise":
        weights = torch.where(area < alpha, 1.5, torch.where(area < beta, 1.0, 0.5))
    else:
        raise ValueError("Invalid method for size weighting.")

    return weights

@weighted_loss
def dkfiou_loss(pred,
               target,
               pred_decode=None,
               targets_decode=None,
               fun=None,
               beta=1.0 / 9.0,
               eps=1e-6,

               size_weight_method="sqrt",
               
                ):
    """Kalman filter IoU loss.

    Args:
        pred (torch.Tensor): Predicted bboxes.
        target (torch.Tensor): Corresponding gt bboxes.
        pred_decode (torch.Tensor): Predicted decode bboxes.
        targets_decode (torch.Tensor): Corresponding gt decode bboxes.
        fun (str): The function applied to distance. Defaults to None.
        beta (float): Defaults to 1.0/9.0.
        eps (float): Defaults to 1e-6.

    Returns:
        loss (torch.Tensor)
    """
    xy_p = pred[:, :2]
    xy_t = target[:, :2]
    wh_t = targets_decode[:, 2:4]



    _, Sigma_p = xy_wh_r_2_xy_sigma(pred_decode)
    _, Sigma_t = xy_wh_r_2_xy_sigma(targets_decode)
    # print("Sigma_p:", Sigma_p)
    # print("Sigma_t:", Sigma_t)
    # print("NaN in Sigma_p:", torch.isnan(Sigma_p).any())
    # print("NaN in Sigma_t:", torch.isnan(Sigma_t).any())

    # Smooth-L1 norm
    diff = torch.abs(xy_p - xy_t)
    xy_loss = torch.where(diff < beta, 0.5 * diff * diff / beta,
                          diff - 0.5 * beta).sum(dim=-1)
    # KLD
    # delta_mu = xy_p - xy_t
    # sigma_inv = torch.inverse(Sigma_t)
    # M_dis = torch.bmm(torch.bmm(delta_mu.unsqueeze(1), sigma_inv), delta_mu.unsqueeze(2)).squeeze()
    # xy_loss = torch.log(M_dis + 1)

    Vb_p = 4 * Sigma_p.det().sqrt()
    Vb_t = 4 * Sigma_t.det().sqrt()
    # print("Vb_p:", Vb_p)
    # print("Vb_t:", Vb_t)
    K = Sigma_p.bmm((Sigma_p + Sigma_t).inverse())
    Sigma = Sigma_p - K.bmm(Sigma_p)
    Vb = 4 * Sigma.det().sqrt()
    Vb = torch.where(torch.isnan(Vb), torch.full_like(Vb, 0), Vb)
    KFIoU = Vb / (Vb_p + Vb_t - Vb + eps)

    # area = wh_t[:, 0] * wh_t[:, 1]
    # area = wh_t[:, 0] * wh_t[:, 1] + 1
    area = torch.clamp(wh_t[:, 0] * wh_t[:, 1] + 1, min=1e-3)

    # aspect-raio
    wh_t[:, 0] = torch.where(wh_t[:, 0] == 0, torch.ones_like(wh_t[:, 0]), wh_t[:, 0])
    wh_t[:, 1] = torch.where(wh_t[:, 1] == 0, torch.ones_like(wh_t[:, 1]), wh_t[:, 1])
    aspect_ratio = torch.max(wh_t[:, 0], wh_t[:, 1]) / torch.min(wh_t[:, 0], wh_t[:, 1])

    aspect_ratio = torch.clamp(aspect_ratio, max=70.0)


    R_max_tensor = torch.tensor(70.0, dtype=torch.float32, device=aspect_ratio.device)

    beta_R = aspect_ratio / (1 + aspect_ratio)



    # print("area:", area)
    # area = wh_t[:, 0] * wh_t[:, 1]/(256 * 256)
    if fun == 'ln':
        kf_loss = -torch.log(KFIoU + eps)
    elif fun == 'exp':
        kf_loss = torch.exp(1 - KFIoU) - 1
    else:
        kf_loss = 1 - KFIoU

    size_weights = size_weighting(area, method=size_weight_method)
    size_weights = torch.where(torch.isnan(size_weights), torch.full_like(size_weights, 1.0), size_weights)

    loss = (size_weights * xy_loss + beta_R * kf_loss).clamp(0)
    # loss = (xy_loss + kf_loss).clamp(0)

    return loss


@ROTATED_LOSSES.register_module()
class DKFLoss(nn.Module):
    """Kalman filter based loss.

    Args:
        fun (str, optional): The function applied to distance.
            Defaults to 'log1p'.
        reduction (str, optional): The reduction method of the
            loss. Defaults to 'mean'.
        loss_weight (float, optional): The weight of loss. Defaults to 1.0.

    Returns:
        loss (torch.Tensor)
    """

    def __init__(self,
                 fun='none',
                 reduction='mean',
                 loss_weight=1.0,
                 **kwargs):
        super(DKFLoss, self).__init__()
        assert reduction in ['none', 'sum', 'mean']
        assert fun in ['none', 'ln', 'exp']
        self.fun = fun
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self,
                pred,
                target,
                weight=None,
                avg_factor=None,
                pred_decode=None,
                targets_decode=None,
                reduction_override=None,
                **kwargs):
        """Forward function.

        Args:
            pred (torch.Tensor): Predicted convexes.
            target (torch.Tensor): Corresponding gt convexes.
            weight (torch.Tensor, optional): The weight of loss for each
                prediction. Defaults to None.
            avg_factor (int, optional): Average factor that is used to average
                the loss. Defaults to None.
            pred_decode (torch.Tensor): Predicted decode bboxes.
            targets_decode (torch.Tensor): Corresponding gt decode bboxes.
            reduction_override (str, optional): The reduction method used to
               override the original reduction method of the loss.
               Defaults to None.

        Returns:
            loss (torch.Tensor)
        """
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)
        if (weight is not None) and (not torch.any(weight > 0)) and (
                reduction != 'none'):
            return (pred * weight).sum()
        if weight is not None and weight.dim() > 1:
            assert weight.shape == pred.shape
            weight = weight.mean(-1)

        return dkfiou_loss(
            pred,
            target,
            fun=self.fun,
            weight=weight,
            avg_factor=avg_factor,
            pred_decode=pred_decode,
            targets_decode=targets_decode,
            reduction=reduction,
            **kwargs) * self.loss_weight
