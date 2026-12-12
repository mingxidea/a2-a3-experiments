"""Reframe archived A3R3 payloads with frozen A6 and independently verify A3R4."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import codec_a3r4 as frozen
from codec_a3r4_compact import read


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for source in ("kodim03", "kodim13", "kodim23"):
        for rate in ("R020", "R055", "R120"):
            key = f"{source}-{rate}"
            base = args.input / key
            original = (base / "content.bin").read_bytes()
            if hashlib.sha256(original[:-32]).digest() != original[-32:]:
                raise ValueError(f"Original A3R3 SHA-256 trailer mismatch: {key}")
            old = frozen.a3r3_segments(original)
            upgraded = frozen.reframe(original)
            decoded = read(upgraded)
            old_meta = old["header"]
            fields = ("caption", "scale", "offset", "rank", "projection_seed", "seed", "denoise_steps",
                      "bits", "size", "shared_model", "source_width", "source_height")
            for field in fields:
                if old_meta[field] != decoded.meta[field]:
                    raise ValueError(f"Metadata changed: {key}/{field}")
            offset = old_meta["offset"]
            caption_end = decoded.sizes["header_bytes"] + decoded.sizes["caption_bytes"]
            payload_start = caption_end + decoded.sizes["cdf_bytes"]
            cdf = [0, *np.frombuffer(upgraded[caption_end:payload_start], dtype="<u2").tolist(), 65536]
            if offset >= 0 or cdf != old["cdf"] or upgraded[payload_start:-4] != old["payload"]:
                raise ValueError(f"CDF or rANS payload changed: {key}")
            reference_path = base / "reference.npy"
            reference = np.load(reference_path, allow_pickle=False)
            if reference.dtype != np.float32 or not np.array_equal(reference, decoded.vector):
                raise ValueError(f"Sender reference vector differs: {key}")
            dest = args.output / key
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "content.bin").write_bytes(upgraded)
            (dest / "reference.npy").write_bytes(reference_path.read_bytes())
            rows.append(dict(source=source, rate=rate, conversion="A3R3 to A3R4, rANS payload copied",
                             a3r3_content_bytes=len(original), a3r4_content_bytes=len(upgraded),
                             a3r3_sha256=sha(original), a3r4_sha256=sha(upgraded),
                             rans_sha256=sha(old["payload"]), rans_bytes=len(old["payload"]),
                             decoded_theta_sha256=sha(decoded.vector.astype("<f4").tobytes()),
                             sender_reference_file_sha256=sha(reference_path.read_bytes()),
                             max_abs_error=0, metadata={k: old_meta[k] for k in fields}))
    print(json.dumps(dict(frozen_reframe_script_sha256=sha(Path(frozen.__file__).read_bytes()), rows=rows), indent=2))


if __name__ == "__main__":
    main()
