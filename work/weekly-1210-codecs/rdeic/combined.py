"""Validate the two complete RDEIC operating points and join their Kodak24 panels."""
import csv
import struct

import codec
import half
import metrics


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def byte_accounting(row, outer_bytes):
    blob = (codec.ROOT/row["stream"]).read_bytes()
    latent_height, latent_width, streams = struct.unpack_from(">III", blob, outer_bytes)
    if streams != 2:
        raise ValueError(f"Expected two native entropy streams in {row['stream']}")
    coded_width = latent_width * 64
    coded_height = latent_height * 64
    divisor = 2 if outer_bytes else 1
    if (coded_width, coded_height) != (int(row["width"])//divisor, int(row["height"])//divisor):
        raise ValueError(f"Coded dimensions do not match container for {row['stream']}")
    offset, entropy = outer_bytes + 12, 0
    for _ in range(streams):
        length, = struct.unpack_from(">I", blob, offset)
        if not length:
            raise ValueError(f"Empty entropy stream in {row['stream']}")
        offset += 4 + length
        entropy += length
    if offset != len(blob) or offset != int(row["stream_bytes"]):
        raise ValueError(f"Invalid entropy or container length for {row['stream']}")
    return dict(coded_width=coded_width, coded_height=coded_height, payload_bytes=entropy,
                header_bytes=offset-entropy, outer_header_bytes=outer_bytes)


def main():
    metrics.RESULTS = half.RESULTS
    metrics.main()
    native = read(codec.RESULTS/"per-image.csv")
    reduced = read(half.RESULTS/"per-image.csv")
    if len(native) != 24 or len(reduced) != 24:
        raise ValueError("Both verified Kodak24 operating points are required")
    for full, small in zip(native, reduced):
        common = ("source", "width", "height", "reference", "reference_sha256")
        if any(full[k] != small[k] for k in common):
            raise ValueError(f"Misaligned source at {full['source']}")
        size = int(small["stream_bytes"])
        with (codec.ROOT/small["stream"]).open("rb") as stream:
            header = stream.read(half.HEADER.size)
        if (size != int(small["payload_bytes"]) + half.HEADER.size
                or half.HEADER.unpack(header) != (
                    half.MAGIC, half.PROFILE, int(full["width"]), int(full["height"]))):
            raise ValueError(f"Inconsistent half-resolution container {small['stream']}")
    rows = [
        row | byte_accounting(row, outer_size)
        for panel, outer_size in ((native, 0), (reduced, half.HEADER.size)) for row in panel
    ]
    metrics.write_rows(codec.RESULTS/"combined-per-image.csv", rows)
    metrics.write_rows(codec.RESULTS/"combined-summary.csv",
                       read(codec.RESULTS/"summary.csv") + read(half.RESULTS/"summary.csv"))


if __name__ == "__main__":
    main()
