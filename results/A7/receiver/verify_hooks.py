"""Exercise 240 dynamic hooks against the untouched archived merged_layers on CPU."""
import argparse
import json
from pathlib import Path
import sys

from sampler import dynamic_layers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a2", type=Path, default=Path("/root/cloud-storage/A2-kodak24"))
    args = parser.parse_args()
    sys.path.append(str(args.a2))
    import torch
    import receiver
    receiver.native.codec.torch = torch
    torch.manual_seed(42)
    model = torch.nn.ModuleList([torch.nn.Linear(8, 8, bias=False) for _ in range(240)]).bfloat16()
    x = torch.randn(1, 7, 8, dtype=torch.bfloat16)

    def factors(rank):
        return {str(i): (torch.randn(rank, 8).bfloat16(), torch.randn(8, rank).bfloat16())
                for i in range(len(model))}

    content, style = factors(1), factors(4)
    outputs = lambda: torch.stack([m(x) for m in model])
    with torch.inference_mode():
        base = outputs()
        with receiver.merged_layers(model, [(content, 1.), (style, 1.)]):
            static = outputs()
        with dynamic_layers(model, content, style) as state:
            active = outputs()
            state["base_view"] = True
            shared = outputs()
        post = outputs()
    if not (torch.equal(active, static) and torch.equal(shared, base) and torch.equal(post, base)):
        raise RuntimeError("Dynamic-hook equivalence failure")
    print(json.dumps(dict(layers=240, dtype="bfloat16", device="cpu", seed=42, rank_content=1, rank_style=4,
                          s0_max_abs_error=(active-static).abs().max().item(),
                          base_view_max_abs_error=(shared-base).abs().max().item(), hook_cleanup=True)))


if __name__ == "__main__":
    main()
