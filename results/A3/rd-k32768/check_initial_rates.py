"""Measure the initial operating points and the CDF framing cost before training."""
import csv
from pathlib import Path

import numpy as np
import torch

import codec
import fit


def main():
    experiment = fit.experiment_module()
    import rd

    codec.initialize()
    torch.set_num_threads(1)
    index = torch.zeros(1, dtype=torch.long)
    rows = []
    for source in codec.SOURCES:
        meta, vector, _ = fit.read_seed(experiment, source)
        theta = torch.from_numpy(vector)
        for point, target, _ in codec.POINTS:
            scale, prior, _ = fit.initial(theta, meta, target, index)
            body, expected = fit.encode(meta, theta, scale, prior, index)
            old, old_expected = rd.encode(meta, theta, scale, prior, index)
            _, actual = codec.decode(body)
            assert np.array_equal(expected, actual) and np.array_equal(actual, old_expected)
            rows.append(dict(source=source, point=point, target=target,
                             installed_bytes=len(body) + 11, bpp=codec.measured_bpp(body, meta),
                             a3r1_installed_bytes=len(old) + 11,
                             saved_bytes=len(old) - len(body), max_abs_error=0))
    output = Path(__file__).with_name("initial_rate_check.csv")
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
