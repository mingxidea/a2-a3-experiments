"""R03 ten-profile training losses and the detached train-only PLCC queue."""
import math

import torch
from torch.nn import functional as F


class PredictionQueue:
    def __init__(self, capacity):
        self.capacity = capacity
        self.state = None

    @torch.no_grad()
    def append(self, prediction, target):
        if self.capacity:
            self.state = tuple(x[-self.capacity:].detach().clone()
                               for x in self.with_batch(prediction.float(), target.float()))

    def with_batch(self, prediction, target):
        if self.state is None:
            return prediction, target
        return (torch.cat((self.state[0], prediction)), torch.cat((self.state[1], target)))

    def restore(self, state, device):
        if state is not None:
            pred, target = state
            if (pred.shape != target.shape or pred.ndim != 2 or pred.shape[1] != 10
                    or not 0 < len(pred) <= self.capacity):
                raise ValueError("Invalid saved prediction queue")
            self.state = tuple(x.detach().to(device=device, dtype=torch.float32) for x in state)


def correlation_loss(prediction, target):
    x = prediction - prediction.mean(0)
    y = target - target.mean(0)
    # Constant predictions still receive a learning signal. A constant label
    # column has no ordering information and contributes neither loss nor grad.
    y_ss = y.square().sum(0)
    valid = (y_ss > 1e-12).to(prediction.dtype)
    scale = (x.square().sum(0).clamp_min(1e-12) * y_ss.clamp_min(1e-12)).sqrt()
    corr = (x * y).sum(0).div(scale).clamp(-1, 1)
    return ((1 - corr) * valid).sum() / valid.sum().clamp_min(1)


def pairwise_loss(prediction, target, margin=0.05):
    left, right = torch.triu_indices(len(prediction), len(prediction), offset=1, device=prediction.device)
    signs = (target[left] - target[right]).sign()
    valid = signs.ne(0).to(prediction.dtype)
    per_style = (F.relu(margin - signs * (prediction[left] - prediction[right])) * valid).sum(0)
    counts = valid.sum(0)
    return (per_style / counts.clamp_min(1)).sum() / counts.gt(0).sum().clamp_min(1)


def style_loss(prediction, target, weight, rank_loss, queue):
    prediction, target = prediction.float(), target.float()
    regression = F.smooth_l1_loss(prediction, target, beta=0.1)
    if rank_loss == "plcc":
        ordering = correlation_loss(*queue.with_batch(prediction, target))
    elif rank_loss == "pairwise":
        ordering = pairwise_loss(prediction, target)
    else:
        raise ValueError(f"Unknown ranking objective: {rank_loss}")
    return regression + weight * ordering, regression.detach(), ordering.detach()


def learning_rate_factor(step, total):
    """One-based updates; 10% linear warmup, cosine to zero after the final update."""
    if not 1 <= step <= total:
        raise ValueError("Learning-rate step outside budget")
    warmup = max(1, math.ceil(0.1 * total))
    if step <= warmup:
        return 0.1 + 0.9 * (step - 1) / max(warmup - 1, 1)
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup + 1)))
