"""Reproduce the FR gate initialization controls with deterministic synthetic image pairs."""

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from r03_model import WEIGHTS, first_step_snapshot, make_model, verify_first_step


def run_control(repo, gate_init, seed, device, images):
    model, groups = make_model(repo, "fr", "mid-bridge", gate_init, seed)
    initial_sha = {"weight_pool": hashlib.sha256(), "remaining_state": hashlib.sha256()}
    for name, tensor in sorted(model.state_dict().items()):
        digest = initial_sha["weight_pool" if name.startswith("weight_pool.") else "remaining_state"]
        digest.update(f"{name}\0{tensor.dtype}\0{tuple(tensor.shape)}\0".encode())
        digest.update(memoryview(tensor.contiguous().reshape(-1).view(torch.uint8).numpy()))
    model.to(device)
    middle = {"weight_pool", "dim_reduce", "sa_attn_blks"}
    optimizer = torch.optim.AdamW([
        {"params": [p for p in block.parameters() if p.requires_grad],
         "lr": 3e-5 if name in middle else 1e-4} for name, block in groups.items()
    ], weight_decay=.01)
    target, reference, labels = images
    receipts = []
    # dL/dh = W_last^T * dL/dz is zero when W_last = 0. The second step tests
    # whether the first update to W_last allows the earlier layers to learn.
    for step in range(2 if gate_init == "zero-last" else 1):
        optimizer.zero_grad(set_to_none=True)
        snapshot = first_step_snapshot(model)
        ranges = {}

        def record_range(level):
            def record(module, inputs, output):
                values = output.detach()
                ranges[level] = [float(values.amin()), float(values.amax())]
            return record

        hooks = [gate.register_forward_hook(record_range(str(i))) for i, gate in enumerate(model.weight_pool)]
        try:
            prediction = model.forward_cross_attention(target, reference).sigmoid()
        finally:
            for hook in hooks:
                hook.remove()
        loss = F.smooth_l1_loss(prediction, labels, beta=.1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        audit = verify_first_step(model, groups, snapshot, gate_init, optimizer=optimizer)
        convs = audit["weight_pool_convs"]
        moved = sorted(name for name, item in convs.items() if item["gradient_backed_update"])
        if gate_init == "transfer":
            expected = []
        elif gate_init == "zero-last" and step == 0:
            expected = sorted(f"weight_pool.{i}.4.weight" for i in range(5))
        else:
            expected = sorted(convs)
        constant_half = all(low == high == .5 for low, high in ranges.values())
        initial_gate_ok = (step > 0 or gate_init == "kadid" or constant_half) and len(ranges) == 5
        # A negative control should fail only its 15-convolution update gate.
        expected_violations = {f"Gate convolution has no gradient-backed update: {name}"
                               for name in convs if name not in expected}
        valid = moved == expected and initial_gate_ok and set(audit["violations"]) == expected_violations
        receipts.append(dict(step=step + 1, loss=float(loss.detach()), gate_output_ranges=ranges,
                             gradient_backed_weights=moved, control_agrees_with_chain_rule=valid, audit=audit))
        del snapshot
    return {"initial_state_sha256": {key: value.hexdigest() for key, value in initial_sha.items()}, "steps": receipts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=20261120)
    args = parser.parse_args()
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    generator = torch.Generator(device="cpu").manual_seed(args.seed + 1)
    images = [torch.rand(shape, generator=generator).to(args.device)
              for shape in [(2, 3, 96, 96), (2, 3, 96, 96), (2, 10)]]
    controls = {gate: run_control(args.repo, gate, args.seed, args.device, images)
                for gate in ("transfer", "zero-last", "kadid")}
    matched = len({result["initial_state_sha256"]["remaining_state"] for result in controls.values()}) == 1
    distinct = len({result["initial_state_sha256"]["weight_pool"] for result in controls.values()}) == len(controls)
    passed = matched and distinct and all(step["control_agrees_with_chain_rule"]
                                          for result in controls.values() for step in result["steps"])
    code = [Path(__file__), Path(__file__).with_name("r03_model.py")]
    report = dict(purpose="CFANet FR gradient connectivity on procedural image pairs", device=args.device,
                  dtype=str(images[0].dtype), seed=args.seed, input_shape=list(images[0].shape),
                  supervision="Independent seeded random ten-dimensional targets; smooth L1 beta=0.1",
                  optimizer={"type": "AdamW", "head_lr": 1e-4, "middle_lr": 3e-5, "weight_decay": .01,
                             "clip_grad_norm": 1.0},
                  versions={"torch": str(torch.__version__), "pyiqa": version("pyiqa"), "timm": version("timm")},
                  weight_sha256={key: value[1] for key, value in WEIGHTS.items()},
                  code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in code},
                  nongate_initial_state_identical=matched, gate_initial_states_distinct=distinct,
                  all_controls_as_expected=passed, controls=controls)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for gate, result in controls.items():
        print(gate, [len(step["gradient_backed_weights"]) for step in result["steps"]], "of 15", flush=True)
    if not passed:
        raise SystemExit(f"Unexpected gradient control result, inspect {args.output}")


if __name__ == "__main__":
    main()
