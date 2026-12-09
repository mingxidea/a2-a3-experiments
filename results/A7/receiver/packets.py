"""Decode both installed and first-use A3/A6 streams, checking against sender evidence."""
import hashlib

import numpy as np


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def under(root, relative):
    root = root.resolve()
    path = (root / relative).resolve()
    require(path.is_relative_to(root), f"Path outside archive: {relative}")
    return path


def verified_stream(codec, wire, registry, registry_dir, root, row):
    source, tag, style = (row[k] for k in ("source", "tag", "style"))
    key = f"{source}-{tag}"
    require(row["key"] == key, f"Key mismatch: {key}")
    path = under(root, row["stream"])
    cold_path = path.with_name(style + ".first-use.bin")
    cold_path = under(root, row.get("first_use_stream", cold_path))
    warm, cold = path.read_bytes(), cold_path.read_bytes()
    require(sha(warm) == row["stream_sha256"], f"Installed checksum: {path}")
    if row.get("first_use_stream_sha256"):
        require(sha(cold) == row["first_use_stream_sha256"], f"Cold checksum: {path}")
    parts = list(wire.unpack(path))
    request = (3, bytes([wire.STYLES.index(style)]))
    require(len(parts) == 2 and parts[0][0] == 1 and parts[1] == request, f"Installed TLV: {path}")
    frame = parts[0][1]
    entry = registry[style]
    bank = under(registry_dir, entry["bank"])
    bank_bytes = bank.read_bytes()
    require(sha(bank_bytes) == entry["bank_sha256"] == row["style_sha256"], f"Bank checksum: {bank}")
    require(list(wire.unpack(cold_path)) == [parts[0], (2, bank_bytes), request], f"Cold TLV: {cold_path}")
    require(sha(frame) == row["content_frame_sha256"], f"Content checksum: {path}")
    if frame[:4] == b"A3R3":
        require(hashlib.sha256(frame[:-32]).digest() == frame[-32:], f"A3R3 checksum: {path}")
        meta, decoded = codec._legacy_decode(frame)
    else:
        meta, decoded = codec.decode(frame)
    expected = under(root, row.get("reference_npy", "fit/" + key + "/reference.npy"))
    if expected.is_file():
        original = np.load(expected, allow_pickle=False)
        require(original.shape == decoded.shape and np.array_equal(original, decoded),
                f"Independent sender coefficient comparison: {path}")
    # The frozen sender manifest carries the exact decoded float32 vector hash,
    # also usable when the archival copy omits fit/reference.npy.
    require(np.isfinite(decoded).all() and sha(decoded.astype("<f4").tobytes()) == row["theta_sha256"],
            f"Independent sender coefficient digest: {path}")
    pixels = meta["source_width"] * meta["source_height"]
    require(pixels == 393216 and meta["caption"] == row["caption"], f"Source binding: {path}")
    require(len(warm) == row["installed_bytes"] and len(cold) == row.get("first_use_bytes", len(cold))
            and len(cold) * 8 / pixels == row["first_use_bpp"]
            and len(warm) * 8 / pixels == row["bpp"], f"Wire accounting: {path}")
    info = dict(input_sha256=sha(warm), first_use_sha256=sha(cold), content_frame_sha256=sha(frame),
                theta_sha256=row["theta_sha256"], style_sha256=entry["bank_sha256"],
                max_abs_error=0, installed_bytes=len(warm), first_use_bytes=len(cold),
                installed_bpp=len(warm)*8/pixels, first_use_bpp=len(cold)*8/pixels,
                packet_format=frame[:4].decode("ascii"))
    return (meta, decoded, path), bank, info
