# models_sumas/unified_iou.py
import torch
import torch.nn as nn

EPS = 1e-7

def _area(box):
    w = (box[..., 2] - box[..., 0]).clamp(min=0)
    h = (box[..., 3] - box[..., 1]).clamp(min=0)
    return w * h

def bbox_iou(box1, box2):
    inter_x1 = torch.max(box1[..., 0], box2[..., 0])
    inter_y1 = torch.max(box1[..., 1], box2[..., 1])
    inter_x2 = torch.min(box1[..., 2], box2[..., 2])
    inter_y2 = torch.min(box1[..., 3], box2[..., 3])
    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter = inter_w * inter_h
    area1 = _area(box1)
    area2 = _area(box2)
    union = area1 + area2 - inter + EPS
    return inter / union

class UnifiedIoULoss(nn.Module):
    def __init__(self, reduction='mean', center_weight=0.5):
        super().__init__()
        self.reduction = reduction
        self.center_weight = center_weight

    def forward(self, preds, targets):
        """
        preds/targets: (...,4) in x1,y1,x2,y2 format
        returns scalar loss
        """
        iou = bbox_iou(preds, targets)
        base = 1 - iou
        p_cent = (preds[..., :2] + preds[..., 2:]) / 2.0
        t_cent = (targets[..., :2] + targets[..., 2:]) / 2.0
        center_dist = ((p_cent - t_cent) ** 2).sum(dim=-1)
        diag = ((targets[..., 2] - targets[..., 0]) ** 2 + (targets[..., 3] - targets[..., 1]) ** 2).clamp(min=EPS)
        center_term = center_dist / diag
        loss = base + self.center_weight * center_term
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss
