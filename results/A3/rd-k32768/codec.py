"""Binary A3R2 content frames backed by CompressAI rANS."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import zlib

import numpy as np

PREFIX = struct.Struct("<4sHH")
CHECKSUM_BYTES = 32
K = 32768
RATE_CEILING = .24
POINTS = (
    ("R020", .020, 1.00), ("R035", .035, .60), ("R055", .055, .30),
    ("R080", .080, .12), ("R120", .120, .044), ("R160", .160, .018),
    ("R220", .220, .006),
)
SOURCES = ("kodim03", "kodim13", "kodim23")


def extension(name):
    root = Path(os.environ.get("A3_COMPRESSAI_ROOT",
        "/root/cloud-storage/a2-style-compressai-demo/denv/lib/python3.12/site-packages/compressai"))
    filename = next((p for p in root.glob(name + ".*") if p.suffix in (".so", ".pyd")), None)
    if filename is None:
        from importlib import import_module
        return import_module("compressai." + name)
    spec = importlib.util.spec_from_file_location(name, filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def initialize():
    global ANS, CXX
    ANS, CXX = extension("ans"), extension("_CXX")


def pack(meta, codes, scale, cdf, offset):
    header = json.dumps(dict(meta, size=len(codes), bits=32, scale=float(scale), offset=offset),
                        ensure_ascii=False, allow_nan=False, sort_keys=True,
                        separators=(",", ":")).encode("utf-8")
    table = zlib.compress(np.asarray(cdf, dtype="<u4").tobytes(), 9)
    payload = ANS.RansEncoder().encode_with_indexes(
        codes.tolist(), [0] * len(codes), [cdf], [len(cdf)], [offset])
    frame = PREFIX.pack(b"A3R2", len(header), len(table)) + header + table + payload
    return frame + hashlib.sha256(frame).digest()


def decode(frame):
    if len(frame) < PREFIX.size + CHECKSUM_BYTES:
        raise ValueError("Truncated A3R2 packet")
    magic, header_size, table_size = PREFIX.unpack_from(frame)
    header_end = PREFIX.size + header_size
    table_end = header_end + table_size
    payload_end = len(frame) - CHECKSUM_BYTES
    if magic != b"A3R2" or payload_end - table_end < 8:
        raise ValueError("Invalid A3R2 packet boundaries")
    if hashlib.sha256(frame[:payload_end]).digest() != frame[payload_end:]:
        raise ValueError("A3R2 checksum mismatch")
    header = json.loads(frame[PREFIX.size:header_end])
    offset = header["offset"]
    scale = header["scale"]
    if header["size"] != K or type(offset) is not int or not -127 <= offset <= -1:
        raise ValueError("Invalid A3R2 symbol table parameters")
    if not math.isfinite(scale) or not 0 < scale <= 1e6:
        raise ValueError("Invalid A3R2 scale")
    raw = zlib.decompress(frame[header_end:table_end])
    cdf = np.frombuffer(raw, dtype="<u4").tolist()
    if (len(cdf) != -2 * offset + 3 or cdf[0] != 0 or cdf[-1] != 65536
            or any(b <= a for a, b in zip(cdf, cdf[1:]))):
        raise ValueError("Invalid A3R2 CDF")
    codes = ANS.RansDecoder().decode_with_indexes(
        frame[table_end:payload_end], [0] * K, [cdf], [len(cdf)], [offset])
    return header, (np.asarray(codes, dtype="float64") * scale).astype("<f4")


def measured_bpp(frame, meta):
    # Two A2 wire prefixes (5 B each) and one installed-style ID (1 B).
    return 8 * (len(frame) + 11) / (meta["source_width"] * meta["source_height"])
