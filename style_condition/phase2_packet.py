"""Standalone Phase 2 UniLoRA vector packet. All variable fields count as bytes."""

import hashlib
import json
from pathlib import Path
import struct

import numpy as np


MAGIC = b"VU1\x00"
PREFIX = struct.Struct("<4sH")
CHECKSUM_BYTES = 32
LENGTH_LIMIT = 1_048_576
PRECISIONS = (4, 8, 16, 32)
FIELDS = {"shared_model", "caption", "source_width", "source_height", "width", "height",
          "bits", "rank", "size", "projection_seed", "seed", "denoise_steps", "scale"}


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def validate_header(header):
    if not isinstance(header, dict) or header.keys() != FIELDS:
        raise ValueError("Unexpected packet fields")
    identity = header["shared_model"]
    if not isinstance(identity, str) or len(identity) != 64 or any(c not in "0123456789abcdef" for c in identity):
        raise ValueError("Shared model identity must be a SHA-256 digest")
    caption = header["caption"]
    if not isinstance(caption, str) or not caption.strip() or len(caption.encode("utf-8")) > 4096:
        raise ValueError("Invalid fixed receiver caption")
    for key, lo, hi in (("source_width", 1, 32768), ("source_height", 1, 32768),
                        ("width", 64, 2048), ("height", 64, 2048), ("rank", 1, 64),
                        ("size", 1, LENGTH_LIMIT), ("denoise_steps", 1, 1000),
                        ("seed", 0, 2**32 - 1), ("projection_seed", 0, 2**32 - 1)):
        value = header[key]
        if type(value) is not int or not lo <= value <= hi:
            raise ValueError(f"Invalid {key}")
    if header["width"] % 16 or header["height"] % 16:
        raise ValueError("Receiver dimensions must be multiples of 16")
    if type(header["bits"]) is not int or header["bits"] not in PRECISIONS:
        raise ValueError("Unsupported precision")
    scale = header["scale"]
    if type(scale) not in (float, int) or not 0 < scale <= 1e6:
        raise ValueError("Invalid quantization scale")
    if header["bits"] == 32 and scale != 1:
        raise ValueError("The FP32 reference has unit scale")


def write_packet(path, vector, **settings):
    vector = np.asarray(vector, dtype="<f4")
    if vector.ndim != 1 or not 1 <= vector.size <= LENGTH_LIMIT or not np.isfinite(vector).all():
        raise ValueError("Expected a bounded finite adapter vector")
    bits = settings["bits"]
    if bits not in PRECISIONS:
        raise ValueError("Unsupported precision")
    scale = 1.0
    if bits == 32:
        body = vector.tobytes()
    else:
        max_code = 2**(bits - 1) - 1
        scale = float(np.max(np.abs(vector))) / max_code or 1.0
        codes = np.rint(vector.astype(np.float64) / scale).clip(-max_code, max_code)
        if bits == 4:
            nibbles = (codes.astype(np.int8) & 15).astype(np.uint8)
            if nibbles.size % 2:
                nibbles = np.append(nibbles, np.uint8(0))
            body = (nibbles[::2] | (nibbles[1::2] << 4)).tobytes()
        else:
            body = codes.astype("i1" if bits == 8 else "<i2").tobytes()
    header = dict(settings, size=vector.size, scale=scale)
    validate_header(header)
    serialized = canonical_json(header)
    data = PREFIX.pack(MAGIC, len(serialized)) + serialized + body
    data += hashlib.sha256(data).digest()
    path = Path(path)
    with path.open("xb") as stream:
        stream.write(data)
    return packet_info(path, header, len(data), len(body), hashlib.sha256(data).hexdigest())


def read_packet(path):
    path = Path(path)
    if path.stat().st_size > LENGTH_LIMIT * 4 + 8192:
        raise ValueError("Packet exceeds maximum length")
    data = path.read_bytes()
    if len(data) < PREFIX.size + CHECKSUM_BYTES:
        raise ValueError("Truncated packet")
    magic, length = PREFIX.unpack_from(data)
    boundary = PREFIX.size + length
    if magic != MAGIC or boundary + CHECKSUM_BYTES > len(data):
        raise ValueError("Bad packet version or header length")
    if hashlib.sha256(data[:-CHECKSUM_BYTES]).digest() != data[-CHECKSUM_BYTES:]:
        raise ValueError("Packet checksum mismatch")
    raw = data[PREFIX.size:boundary]
    header = json.loads(raw)
    validate_header(header)
    if canonical_json(header) != raw:
        raise ValueError("Noncanonical packet header")
    body = data[boundary:-CHECKSUM_BYTES]
    bits, size = header["bits"], header["size"]
    if len(body) != (bits * size + 7) // 8:
        raise ValueError("Wrong vector payload length")
    if bits == 4:
        packed = np.frombuffer(body, dtype=np.uint8)
        if size % 2 and packed[-1] >> 4:
            raise ValueError("Invalid high nibble padding")
        unpacked = np.empty(len(packed) * 2, dtype=np.int8)
        unpacked[::2] = packed & 15
        unpacked[1::2] = packed >> 4
        codes = (unpacked[:size] ^ 8) - 8
    else:
        codes = np.frombuffer(body, dtype={8: "i1", 16: "<i2", 32: "<f4"}[bits])
    if bits != 32 and np.any(codes == -(2**(bits - 1))):
        raise ValueError("Invalid quantization symbol")
    vector = (codes.astype(np.float64) * header["scale"]).astype(np.float32)
    if not np.isfinite(vector).all():
        raise ValueError("Invalid decoded vector")
    return header, vector, packet_info(path, header, len(data), len(body), hashlib.sha256(data).hexdigest())


def packet_info(path, header, nbytes, payload_bytes, digest):
    pixels = header["source_width"] * header["source_height"]
    return {"file": path.name, "sha256": digest, "bytes": nbytes, "payload_bytes": payload_bytes,
            "source_pixels": pixels, "bpp": 8 * nbytes / pixels, "bits": header["bits"]}
