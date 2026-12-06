"""Build the R03 CFANet candidates and audit their first optimizer step."""

import hashlib
import importlib
import math
import os
from pathlib import Path
import sys

import torch
from torch import nn


WEIGHTS = {
    "koniq": ("cfanet_nr_koniq_res50-9a73138b.pth",
              "9a73138beb3748dd6a83365610ac88fa1cd53225342c77fc9ed44a3be461354c"),
    "kadid": ("cfanet_fr_kadid_res50-2c4cc61d.pth",
              "2c4cc61d1377b16d3ae85e19b7c0bb46ab70f285aada61a42692ef7908765c5e"),
}


def checked_weight(repo, key):
    filename, expected = WEIGHTS[key]
    root = Path(os.environ.get("A4_TOPIQ_WEIGHTS", Path(repo) / "work/topiq/weights"))
    path = root / filename
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Official {key} checkpoint SHA-256 differs: {path}")
    return path


def gate_convolutions(model):
    gates = {f"weight_pool.{name}.weight": gate for name, gate in model.weight_pool.named_modules()
             if isinstance(gate, nn.Conv2d)}
    if model.use_ref:
        expected = {f"weight_pool.{level}.{index}.weight" for level in range(5) for index in (0, 2, 4)}
        if gates.keys() != expected:
            raise ValueError("The reference model does not have the expected 15 gate convolutions")
    return gates


@torch.no_grad()
def apply_gate_init(model, repo, gate_init, seed):
    if gate_init == "transfer":
        return
    if not model.use_ref or gate_init not in {"zero-last", "kadid"}:
        raise ValueError(f"Unsupported gate initialization: use_ref={model.use_ref}, {gate_init=}")
    gates = gate_convolutions(model)
    if gate_init == "kadid":
        state = torch.load(checked_weight(repo, "kadid"), map_location="cpu", weights_only=True)
        state = state.get("params", state)
        gate_state = {name.removeprefix("weight_pool."): value for name, value in state.items()
                      if name.startswith("weight_pool.")}
        model.weight_pool.load_state_dict(gate_state, strict=True)
        return

    # Use a private generator so only gates differ across the initialization ablation.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for name, gate in gates.items():
        if name.endswith(".4.weight"):
            gate.weight.zero_()
        else:
            initial = torch.empty(gate.weight.shape, dtype=gate.weight.dtype, device="cpu")
            nn.init.kaiming_normal_(initial, nonlinearity="relu", generator=generator)
            gate.weight.copy_(initial)
        gate.bias.zero_()


def decoder_self_attention(model):
    for decoder in model.attn_blks:
        for layer in decoder.layers:
            yield layer.self_attn


def batch_norms(model):
    groups = {name: module for name, module in model.named_modules()
              if isinstance(module, nn.modules.batchnorm._BatchNorm)}
    if len(groups) != 53 or not all(name.startswith("semantic_model.") for name in groups):
        raise ValueError(f"Expected 53 ResNet50 BatchNorm layers, found {len(groups)}")
    return groups


def make_model(repo, mode, variant, gate_init, seed):
    if mode not in {"nr", "fr"} or variant not in {"post-attention", "mid-bridge", "mid-bridge-layer4"}:
        raise ValueError(f"Unsupported R03 model: {mode}, {variant}")
    if gate_init != "transfer" and (mode != "fr" or variant == "post-attention"):
        raise ValueError("A gate initialization ablation requires an FR mid-bridge candidate")
    repo = Path(repo).resolve(strict=True)
    source = repo / "results/A3/new10-pipeline/style_topiq.py"
    sys.path.insert(0, str(source.parent))
    legacy = importlib.import_module("style_topiq")
    if Path(legacy.__file__).resolve() != source:
        raise RuntimeError("style_topiq resolved outside the requested repository")
    weights = checked_weight(repo, "koniq")
    if mode == "nr":
        model = legacy.load_network(weights=weights)
    else:
        model, _ = legacy.bootstrap(weights, "transfer-nr")
    model.requires_grad_(False)
    torch.manual_seed(seed)
    model.score_linear = legacy.Preference(model, "mlp").head
    apply_gate_init(model, repo, gate_init, seed)
    groups = dict(head=model.score_linear, cross_attention=model.attn_blks, attention_pool=model.attn_pool)
    if variant.startswith("mid-bridge"):
        groups.update(weight_pool=model.weight_pool, dim_reduce=model.dim_reduce, sa_attn_blks=model.sa_attn_blks)
    if variant == "mid-bridge-layer4":
        groups["layer4"] = model.semantic_model.layer4
    for group in groups.values():
        group.requires_grad_(True)
    for module in decoder_self_attention(model):
        module.requires_grad_(False)
    for module in batch_norms(model).values():
        module.requires_grad_(False)
    set_train_mode(model, groups)
    return model, groups


def set_train_mode(model, groups):
    model.eval()
    for name, block in groups.items():
        if name != "layer4":
            block.train()
    for module in decoder_self_attention(model):
        module.eval()
    for module in batch_norms(model).values():
        module.eval()


def first_step_snapshot(model):
    """Call before forward. Hooks measure objective gradients before clipping or AdamW decay."""
    bn = batch_norms(model)
    if any(layer.training or any(p.requires_grad for p in layer.parameters()) for layer in bn.values()):
        raise ValueError("BatchNorm entered training or has trainable affine parameters")
    unused = list(decoder_self_attention(model))
    if any(module.training or any(p.requires_grad for p in module.parameters()) for module in unused):
        raise ValueError("Unused decoder self-attention must be frozen and in eval mode")
    params = dict(model.named_parameters())
    raw, hooks = {}, []

    def capture(name):
        def observe(gradient):
            value = gradient.detach()
            raw[name] = (value.abs().amax(), value.count_nonzero())
        return observe

    for name, p in params.items():
        if p.requires_grad:
            hooks.append(p.register_hook(capture(name)))
    return dict(parameters={k: v.detach().to("cpu", copy=True) for k, v in params.items()},
                trainable={k for k, v in params.items() if v.requires_grad},
                buffers={k: v.detach().to("cpu", copy=True) for k, v in model.named_buffers()},
                bn_names=tuple(bn), raw=raw, hooks=hooks)


def same_bits(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                       b.contiguous().reshape(-1).view(torch.uint8))


@torch.no_grad()
def verify_first_step(model, groups, snapshot, gate_init, optimizer=None):
    """Return a serializable receipt, including failed controls. No decay-only updates count."""
    for hook in snapshot["hooks"]:
        hook.remove()
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    if params.keys() != snapshot["parameters"].keys() or buffers.keys() != snapshot["buffers"].keys():
        raise ValueError("Model parameters or buffers changed identity by name during the step")
    trainable = {name for name, p in params.items() if p.requires_grad}
    violations = []
    if trainable != snapshot["trainable"]:
        violations.append("The trainable parameter set changed during the step")
    decay_factors = {}
    if optimizer is not None:
        if not isinstance(optimizer, torch.optim.AdamW):
            raise ValueError("The optimizer audit expects AdamW's decoupled weight decay")
        for group in optimizer.param_groups:
            factor = 1 - float(group["lr"]) * float(group["weight_decay"])
            for p in group["params"]:
                if id(p) in decay_factors:
                    raise ValueError("Duplicate parameter in optimizer")
                decay_factors[id(p)] = factor
        if set(decay_factors) != {id(params[name]) for name in trainable}:
            violations.append("Optimizer parameter set differs from trainable parameter set")
    frozen_changes, unexpected_grads = [], []
    measured, updated = {}, set()
    convs = gate_convolutions(model)
    gate_report = {}
    for name, p in params.items():
        old = snapshot["parameters"][name]
        now = p.detach().cpu()
        changed = not same_bits(old, now)
        grad = p.grad
        if name not in trainable:
            if changed:
                frozen_changes.append(name)
            if grad is not None:
                unexpected_grads.append(name)
            if name in convs:
                gate_report[name] = dict(trainable=False, parameter_changed=changed,
                                         parameter_delta_abs_max=float((now - old).abs().amax()),
                                         gradient_present=grad is not None, raw_gradient_abs_max=None,
                                         raw_gradient_nonzero=None, gradient_backed_update=False)
            continue
        raw = snapshot["raw"].get(name)
        if raw is None or grad is None:
            violations.append(f"Missing gradient: {name}")
            if name in convs:
                gate_report[name] = dict(trainable=True, parameter_changed=changed, gradient_present=False,
                                         parameter_delta_abs_max=float((now - old).abs().amax()),
                                         raw_gradient_abs_max=None, raw_gradient_nonzero=None, gradient_backed_update=False)
            continue
        raw_max, raw_count = float(raw[0]), int(raw[1])
        delta = (now - old).abs()
        max_delta = float(delta.amax())
        finite = math.isfinite(max_delta) and math.isfinite(raw_max)
        # Check a moved element actually received a nonzero loss gradient. With zero-last
        # gates AdamW can move preceding weights through decoupled weight decay alone.
        difference_from_decay = (now - old.mul(decay_factors[id(p)])).abs() if id(p) in decay_factors else delta
        effective = changed and raw_count > 0 and finite and bool(torch.any(
            (difference_from_decay != 0) & (delta != 0) & (grad.detach().cpu() != 0)))
        if effective:
            updated.add(id(p))
        if not finite:
            violations.append(f"Nonfinite raw gradient or parameter update: {name}")
        item = dict(trainable=True, gradient_present=True, raw_gradient_nonzero=raw_count,
                    raw_gradient_abs_max=raw_max if math.isfinite(raw_max) else None,
                    parameter_changed=changed, parameter_delta_abs_max=max_delta if math.isfinite(max_delta) else None,
                    gradient_backed_update=effective)
        if id(p) in decay_factors:
            item["delta_from_decay_only_abs_max"] = float(difference_from_decay.amax()) if finite else None
        measured[id(p)] = item
        if name in convs:
            gate_report[name] = item
            if not effective:
                violations.append(f"Gate convolution has no gradient-backed update: {name}")
    if frozen_changes or unexpected_grads:
        violations.append("A frozen parameter moved or received a gradient")
    buffer_changes = [name for name, value in buffers.items() if not same_bits(snapshot["buffers"][name], value.cpu())]
    bn = batch_norms(model)
    if (buffer_changes or tuple(bn) != snapshot["bn_names"]
            or any(m.training or any(p.requires_grad for p in m.parameters()) for m in bn.values())):
        violations.append("A frozen buffer or BatchNorm state changed")
    unused = list(decoder_self_attention(model))
    if any(m.training or any(p.requires_grad for p in m.parameters()) for m in unused):
        violations.append("Unused decoder self-attention is no longer frozen and in eval mode")
    summary = {}
    for name, module in groups.items():
        ids = [id(p) for p in module.parameters() if p.requires_grad]
        count = sum(i in updated for i in ids)
        observations = [measured[i] for i in ids if i in measured]
        summary[name] = dict(trainable_tensors=len(ids), tensors_with_gradient=sum(i in measured for i in ids),
                             tensors_with_gradient_backed_update=count,
                             raw_gradient_nonzero=sum(v["raw_gradient_nonzero"] for v in observations),
                             raw_gradient_abs_max=max((v["raw_gradient_abs_max"] for v in observations
                                                       if v["raw_gradient_abs_max"] is not None), default=None),
                             parameter_delta_abs_max=max((v["parameter_delta_abs_max"] for v in observations
                                                          if v["parameter_delta_abs_max"] is not None), default=None))
        if not count:
            violations.append(f"No gradient-backed update in group: {name}")
        if isinstance(module, (nn.ModuleList, nn.Sequential)):
            for index, unit in enumerate(module):
                active = [p for p in unit.parameters() if p.requires_grad]
                if active and not any(id(p) in updated for p in active):
                    violations.append(f"No gradient-backed update in module: {name}.{index}")
    return dict(passed=not violations, violations=violations, gate_initialization=gate_init, groups=summary,
                frozen_bn_modules=len(bn), frozen_bn_names=list(bn), frozen_decoder_self_attention=len(unused),
                checked_optimizer_decay=optimizer is not None,
                checked_bn_affine_tensors=sum(len(list(m.parameters(recurse=False))) for m in bn.values()),
                checked_bn_buffers=sum(len(list(m.buffers(recurse=False))) for m in bn.values()),
                frozen_parameter_tensors=len(params)-len(trainable), changed_frozen_parameters=frozen_changes,
                frozen_parameters_with_grad=unexpected_grads, checked_buffers=len(buffers),
                changed_buffers=buffer_changes, weight_pool_convs=gate_report)
