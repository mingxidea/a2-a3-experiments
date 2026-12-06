"""Keep PyTorch's official pool forward and use its non-overlapping-bin derivative."""
import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode


class DisjointPool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, images, output_shape):
        h, w = images.shape[-2:]
        oh, ow = output_shape
        if h % oh or w % ow:
            raise ValueError(f"Overlapping adaptive pooling bins are unsupported: {(h,w)} -> {(oh,ow)}")
        ctx.factors = (h // oh, w // ow)
        return F.adaptive_avg_pool2d(images, output_shape)

    @staticmethod
    def backward(ctx, grad_out):
        kh, kw = ctx.factors
        per_pixel = grad_out / (kh * kw)
        return per_pixel.repeat_interleave(kh, -2).repeat_interleave(kw, -1), None


class DeterministicMidPools(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        opts = kwargs or {}
        if func is F.adaptive_avg_pool2d:
            image = args[0] if args else opts["input"]
            shape = args[1] if len(args) > 1 else opts["output_size"]
            if image.requires_grad and image.is_cuda:
                shape = (shape, shape) if isinstance(shape, int) else tuple(shape)
                return DisjointPool.apply(image, shape)
        return func(*args, **opts)
