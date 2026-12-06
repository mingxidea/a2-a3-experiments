"""Check the A4 deterministic CUDA derivative against the native pooling on this GPU."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from r03_pool import DeterministicMidPools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(20261120)
    cases = []
    for dtype in (torch.float32, torch.bfloat16):
        for width in (128, 64, 32, 16):
            source = torch.randn(2, 7, width, width, dtype=dtype, device="cuda", requires_grad=True)
            upstream = torch.randn(2, 7, 8, 8, dtype=dtype, device="cuda")
            # Only the independent reference calculation uses the native CUDA backward.
            torch.use_deterministic_algorithms(False)
            native = F.adaptive_avg_pool2d(source, (8, 8))
            (expected,) = torch.autograd.grad(native, source, upstream)
            torch.use_deterministic_algorithms(True)
            with DeterministicMidPools():
                output = F.adaptive_avg_pool2d(source, (8, 8))
            (actual,) = torch.autograd.grad(output, source, upstream)
            cases.append(dict(dtype=str(dtype), input_width=width, output_width=8,
                              forward_bits_equal=torch.equal(native.view(torch.uint8), output.view(torch.uint8)),
                              backward_bits_equal=torch.equal(expected.view(torch.uint8), actual.view(torch.uint8))))
    record = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), cases=cases)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    if not all(x["forward_bits_equal"] and x["backward_bits_equal"] for x in cases):
        raise SystemExit("Mismatch against the native CUDA reference")


if __name__ == "__main__":
    main()
