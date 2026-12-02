"""Single-vector adapters using the pinned author's UniLoRA projection.

Call ``inject`` after adding ``--upstream`` to sys.path. This module deliberately
does not import the author's package until injection. Matrix indexing, count
normalization, initialization and serialization remain upstream implementations.
Only inference toggles and an explicit trainable-vector precision option are added.
"""
from contextlib import nullcontext
import math
import torch
from torch import nn
from torch.nn import functional as F


def layers(model):
    return [m for m in model.modules() if getattr(m, '_vaa_onevector_layer', False)]


def inject(model, rank=4, vector_size=65536, proj_seed=0,
           init_bound=.02, theta_dtype='fp32'):
    """Inject shared upstream vector; returns the 240 matched names for Qwen.

    ``theta_dtype='upstream'`` keeps the base dtype (BF16 on the real model).
    ``'fp32'`` promotes the initialized vector without reinitializing it and is
    useful for FP32 AdamW updates; it is an explicit precision deviation. This
    does not add alpha/r scaling, which the pinned UniLoRA does not use.
    """
    from unilora_utils import inject_unilora
    from unilora.layer import Linear
    if theta_dtype not in ('fp32', 'upstream'):
        raise ValueError('theta_dtype must be fp32 or upstream')
    if vector_size <= 0 or rank <= 0:
        raise ValueError('rank and vector_size must be positive')
    model.requires_grad_(False)
    names = inject_unilora(
        model,
        target_regex=r'transformer_blocks\.\d+\.attn\.(?:to_q|to_k|to_v|to_out\.0)$',
        r=rank, theta_d_length=vector_size, proj_seed=proj_seed,
        dropout=0., init_theta_d_bound=init_bound)
    if not names:
        raise RuntimeError('No QKVO modules matched for UniLoRA')
    if theta_dtype == 'fp32':
        # Keep the Parameter identity shared by all layers and optimizer views.
        parameter = model.unilora_theta_d['default']
        parameter.data = parameter.data.float()

    class ControlledLinear(Linear):
        _vaa_onevector_layer = True

        def forward(self, x, *args, **kwargs):
            result = self.base_layer(x, *args, **kwargs)
            if not self.enabled or self.disable_adapters or self.strength == 0:
                return result.to(x.dtype)
            if self.merged:
                raise RuntimeError('Merged adapters are unsupported by this experiment')
            for adapter in self.active_adapters:
                if adapter not in self.unilora_indices_A.keys():
                    continue
                a, b = self._get_lora_matrices(adapter)
                value = x.to(self.unilora_theta_d[adapter].dtype)
                delta = F.linear(F.linear(self.unilora_dropout[adapter](value), a), b)
                result = result + delta * self.strength
            return result.to(x.dtype)

    for name in names:
        layer = model.get_submodule(name)
        layer.__class__ = ControlledLinear
        layer.enabled, layer.strength = True, 1.
    model.vaa_onevector_meta = {
        'type': 'one_vector', 'rank': rank, 'vector_size': vector_size,
        'proj_seed': proj_seed, 'init_bound': init_bound,
        'theta_dtype': theta_dtype, 'actual_theta_dtype': str(model.unilora_theta_d['default'].dtype),
        'normalization': 'upstream inverse sqrt global index counts',
        'alpha_scaling': 'none (upstream)', 'targets': names}
    return names


def state(model):
    from unilora_utils import collect_unilora_state_dict
    return {k: value.contiguous().clone() for k, value in collect_unilora_state_dict(model).items()}


def load(model, tensors):
    from unilora_utils import load_unilora_state_dict
    if set(tensors) != {'unilora_theta_d'}:
        raise ValueError('One-vector checkpoint keys must contain only unilora_theta_d')
    theta = model.unilora_theta_d['default']
    if tensors['unilora_theta_d'].shape != theta.shape:
        raise ValueError('One-vector checkpoint shape mismatch')
    load_unilora_state_dict(model, tensors)


def enable(model, value):
    for layer in layers(model):
        layer.enabled = bool(value)


def set_strength(model, value):
    if not math.isfinite(value):
        raise ValueError('Nonfinite adapter strength')
    for layer in layers(model):
        layer.strength = float(value)


class BaseModelView(nn.Module):
    """Serial, weight-sharing base prediction compatible with the author's CFG."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def cache_context(self, label):
        if hasattr(self.model, 'cache_context'):
            return self.model.cache_context('base_' + label)
        return nullcontext()

    def forward(self, *args, **kwargs):
        controlled = layers(self.model)
        previous = [layer.enabled for layer in controlled]
        try:
            for layer in controlled:
                layer.enabled = False
            return self.model(*args, **kwargs)
        finally:
            for layer, value in zip(controlled, previous):
                layer.enabled = value
