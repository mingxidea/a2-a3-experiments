"""Audit selected A3R2 packets and quantify the byte and coefficient budgets."""
import csv
import hashlib
import json

import numpy as np

import codec
import fit


def main():
    experiment = fit.experiment_module()
    codec.initialize()
    rows = []
    for record in sorted((fit.ROOT / "fit").glob("*/training.json")):
        data = json.loads(record.read_bytes())
        path = record.with_name("content.bin")
        frame = path.read_bytes()
        header, decoded = codec.decode(frame)
        _, header_bytes, cdf_bytes = codec.PREFIX.unpack_from(frame)
        ref = np.load(record.with_name("reference.npy"), allow_pickle=False)
        rate = codec.measured_bpp(frame, header)
        assert np.array_equal(decoded, ref) and rate == data["measured_bpp"] and rate < .24
        _, initial, seed = fit.read_seed(experiment, data["source"])
        assert hashlib.sha256(seed.read_bytes()).hexdigest() == data["initial_packet_sha256"]
        installed = len(frame) + 11
        overhead = 11 + codec.PREFIX.size + codec.CHECKSUM_BYTES + header_bytes + cdf_bytes
        rows.append(dict(source=data["source"], point=data["tag"], target_bpp=data["target"],
                         measured_bpp=rate, installed_bytes=installed, header_json_bytes=header_bytes,
                         cdf_zlib_bytes=cdf_bytes, rans_bytes=installed - overhead, overhead_fraction=overhead / installed,
                         nonzero_coefficients=int(np.count_nonzero(decoded)), k=len(decoded),
                         initial_vector_rmse=float(np.sqrt(np.mean((decoded - initial) ** 2))),
                         selected_step=data["selected_step"], max_abs_error=0,
                         content_sha256=hashlib.sha256(frame).hexdigest()))
    if rows:
        with (fit.ROOT / "packet_diagnostics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
