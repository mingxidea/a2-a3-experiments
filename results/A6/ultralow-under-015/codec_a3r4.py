"""A3R4 compact binary content frame for ``< 0.015 bpp`` installed-style budgets.

Motivation (A6 handoff §0)
--------------------------
The archived A3R3 container spends ~345 B on non-payload bytes per packet: a
zlib-compressed JSON header (~265 B, of which 83 B is an ASCII hex SHA-256 of the
shared Qwen/UniLoRA model, ~100 B shared constant keys, and the rest the caption),
a zlib wrapper around the 16-bit CDF (27 B), a 32 B SHA-256 trailer, and the 11 B
A2 outer envelope.  VTM and CompressAI streams carry neither a model hash nor a
32 B checksum, so the same Kodak24 photograph cannot be represented at
``0.005 bpp`` (245 B) with that overhead.

A3R4 keeps the payload *bit-identical* (the CompressAI 1.2.8 rANS string is copied
verbatim) and replaces the container with a fixed little-endian binary header, an
implied-by-profile constants table, a raw-DEFLATE or plaintext caption, the CDF
interior nodes only, and a 4 B CRC32.

Layout (little-endian)
----------------------
=====  ======  =====================================================
field  bytes   meaning
=====  ======  =====================================================
magic  4       ``b"A3R4"``
prof   1       profile id (``0x01``); pins every shared constant below
width  2       uint16 original width
height 2       uint16 original height
scale  8       float64 quantisation step; ``0.0`` when ``offset == 0``
offset 1       int8 symbol-table lower bound, ``-127..-1``; ``0`` = text only
flags  1       bit0 = caption is raw DEFLATE (``wbits=-15``), else UTF-8
cap_len 1      uint8 stored caption length
caption        cap_len bytes
cdf    2*n     ``<u2`` interior nodes ``cdf[1:-1]``, ``n = -2*offset+1``
rans          bytes  CompressAI ``RansEncoder`` string, verbatim
crc32  4       ``zlib.crc32`` of every preceding byte
=====  ======  =====================================================

Deliberate deviation from handoff §1.1
--------------------------------------
The handoff tabulates ``scale`` as a 4 B float32, which would make the header 16 B.
The frozen A3 Stage-2 fits do not store float32-representable scales: 211 of the
213 archived checkpoint scales (all 96 R015..R220 packets included) are full
float64 values produced by the square-root bisection, and ``float(np.float32(s)) !=
s`` for those.  Decoding with a rounded float32 step changes ``codes * scale`` in
the last binary digit for a large share of the 32768 coefficients, which directly
contradicts the handoff's own ``max_abs_error == 0`` reframe gate (§1.2).  A 4 B
field cannot carry the 52-bit float64 mantissa, so the header keeps an 8 B float64
step and is 20 B instead of 16 B.  Everything else follows the table exactly: the
``-2*offset+1`` CDF interior, ``caption_len`` byte string, 4 B CRC32 and the 11 B
A2 envelope are unchanged.  The extra 4 B are accounted for in
``packet_audit_a3r4.csv`` and reduce the R005 net payload by 4 B.

Text-only packets (``offset == 0``, the A6 ``R_text`` anchor) carry no CDF and no
rANS string; the receiver reconstructs the all-zero ``K`` vector, so those packets
decode to a zero content vector and the caption alone drives the renderer.

This module is pure ``struct``/``zlib``/``numpy``; the rANS backend is the same
CompressAI 1.2.8 extension the A3 codec uses and is loaded lazily by
:func:`initialize`.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

# Keep the read-only historical result trees free of __pycache__ artefacts.
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

MAGIC = b"A3R4"
PROFILE_ID = 1
# magic, profile, width, height, scale(float64), offset(int8), flags, caption_len
HEADER = struct.Struct("<4sBHHdbbB")
HEADER_BYTES = HEADER.size  # 20
CRC = struct.Struct("<I")
CRC_BYTES = CRC.size  # 4
A2_CONTENT_ENVELOPE = 5
STYLE_REQUEST = 6
ENVELOPE_BYTES = A2_CONTENT_ENVELOPE + STYLE_REQUEST  # 11
TRAILER_BYTES = ENVELOPE_BYTES
CAPTION_MAX = 255
FLAG_CAPTION_DEFLATE = 0x01
FLAG_RESERVED_MASK = 0xFE
K = 32768
KODAK24_PIXELS = 393216

# Every constant the A3R3 JSON header carried is pinned by the profile id.
PROFILES = {
    1: dict(
        shared_model="62f120a5a3452ec6a7f5a6fba1890f3cd2e33776e613e881e1c78078047bc531",
        rank=1,
        projection_seed=0,
        denoise_steps=30,
        seed=42,
        bits=32,
    )
}

ANS = None
CXX = None


# --------------------------------------------------------------------------- rANS
def _extension(name, root=None):
    """Load the CompressAI ``ans``/``_CXX`` extension exactly like the A3 codec."""
    root = Path(root or os.environ.get(
        "A3_COMPRESSAI_ROOT",
        "/root/cloud-storage/a2-style-compressai-demo/denv/lib/python3.12/site-packages/compressai"))
    filename = next((p for p in root.glob(name + ".*") if p.suffix in (".so", ".pyd")), None)
    if filename is None:
        from importlib import import_module
        return import_module("compressai." + name)
    spec = importlib.util.spec_from_file_location(name, filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def initialize(root=None):
    global ANS, CXX
    ANS, CXX = _extension("ans", root), _extension("_CXX", root)
    return ANS, CXX


def require_backend():
    if ANS is None or CXX is None:
        initialize()


# ------------------------------------------------------------------------ helpers
def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def warn_bytes(target, pixels=KODAK24_PIXELS):
    """Exact installed-style byte cap for a nominal bpp budget.

    ``floor`` rather than the historical ``round(bpp*1000)*pixels//8000`` helper,
    which could only express budgets on a 0.001 bpp grid and therefore could not
    represent ``0.0075 bpp`` (it would yield 393 B instead of 368 B).
    """
    return int(math.floor(target * pixels / 8))


# historical alias kept for symmetry with the A3 driver
cap_bytes = warn_bytes


def deflate(blob):
    engine = zlib.compressobj(9, zlib.DEFLATED, -15)
    return engine.compress(blob) + engine.flush()


def inflate(blob):
    return zlib.decompress(blob, -15)


def measured_bpp(frame, meta):
    """Installed-style bpp with the frozen A2 accounting (+11 B per stream)."""
    return 8 * (len(frame) + TRAILER_BYTES) / (meta["source_width"] * meta["source_height"])


def nonzero_coefficients(codes):
    return int(np.count_nonzero(codes))


def _encode_caption(caption):
    raw = caption.encode("utf-8")
    compressed = deflate(raw)
    if len(compressed) < len(raw):
        body, flags = compressed, FLAG_CAPTION_DEFLATE
    else:
        body, flags = raw, 0
    if len(body) > CAPTION_MAX:
        raise ValueError(f"Caption does not fit the {CAPTION_MAX} B field: {len(body)}")
    return body, flags


def _decode_caption(body, flags):
    if flags & FLAG_RESERVED_MASK:
        raise ValueError("A3R4 reserves the upper flag bits")
    text = inflate(body) if flags & FLAG_CAPTION_DEFLATE else body
    return text.decode("utf-8")


def _meta(profile, width, height, scale, offset, caption):
    meta = dict(PROFILES[profile])
    meta.update(size=K, bits=PROFILES[profile]["bits"], width=width, height=height,
                source_width=width, source_height=height, scale=scale, offset=offset,
                caption=caption, profile_id=profile)
    return meta


def _from_meta(meta):
    """Validate the shared constants of an incoming A3R3/A3R4 meta dict.

    ``bits`` is deliberately *not* pinned here: the frozen Stage-1 ``.vup`` packets
    that seed the Stage-2 trainer carry ``bits == 8`` while the A3R3/A3R4 content
    frame always advertises ``bits == 32`` (the decoded vectors are float32).  The
    profile pins 32 for everything the decoder reconstructs.
    """
    profile = PROFILES[PROFILE_ID]
    for key, value in profile.items():
        if key == "bits":
            continue
        if meta.get(key) != value:
            raise ValueError(f"A3R4 profile mismatch on {key}: {meta.get(key)!r} != {value!r}")
    if meta.get("size") != K:
        raise ValueError(f"A3R4 profile mismatch on size: {meta.get('size')!r} != {K}")
    if (meta["width"], meta["height"]) != (meta["source_width"], meta["source_height"]):
        raise ValueError("A3R4 requires render and source geometry to coincide")
    return int(meta["width"]), int(meta["height"])


# ----------------------------------------------------------------------- encoding
def pack_text(meta):
    """Encode the A6 ``R_text`` anchor: caption only, zero content vector."""
    width, height = _from_meta(meta)
    body, flags = _encode_caption(meta["caption"])
    data = HEADER.pack(MAGIC, PROFILE_ID, width, height, 0.0, 0, flags, len(body)) + body
    return data + CRC.pack(zlib.crc32(data) & 0xFFFFFFFF)


def pack(meta, codes, scale, cdf, offset):
    """Encode an A3R4 packet.  Signature-compatible with ``rd-k32768/codec.pack``."""
    require_backend()
    width, height = _from_meta(meta)
    offset = int(offset)
    if not -127 <= offset <= -1:
        raise ValueError(f"Invalid A3R4 symbol-table offset {offset}; use pack_text for offset 0")
    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid A3R4 scale {scale!r}")
    codes = np.asarray(codes, dtype="int64").reshape(-1)
    if codes.size != K:
        raise ValueError(f"A3R4 payload must hold {K} coefficients, got {codes.size}")
    if codes.max() > -offset or codes.min() < offset:
        raise ValueError("Coefficients fall outside the symbol table")
    table = np.asarray(cdf, dtype="<u4").tolist()
    if len(table) != -2 * offset + 3 or table[0] != 0 or table[-1] != 65536:
        raise ValueError("Invalid A3R4 CDF endpoints")
    if any(b <= a for a, b in zip(table, table[1:])):
        raise ValueError("A3R4 CDF must be strictly increasing")
    interior = table[1:-1]
    if any(not 0 < v < 65536 for v in interior):
        raise ValueError("A3R4 CDF interior does not fit uint16")
    body, flags = _encode_caption(meta["caption"])
    payload = ANS.RansEncoder().encode_with_indexes(
        codes.tolist(), [0] * codes.size, [table], [len(table)], [offset])
    data = (HEADER.pack(MAGIC, PROFILE_ID, width, height, scale, offset, flags, len(body)) + body
            + np.asarray(interior, dtype="<u2").tobytes() + payload)
    return data + CRC.pack(zlib.crc32(data) & 0xFFFFFFFF)


def decode(frame):
    """Decode an A3R4 packet.  Signature-compatible with ``rd-k32768/codec.decode``."""
    return _parse(frame)[0], _parse(frame)[1]


def decode_codes(frame):
    """Return the integer rANS symbol vector (the authoritative non-zero count)."""
    return _parse(frame)[2]


def _parse(frame):
    """Shared A3R4 parser -> (meta, float32 vector, integer codes)."""
    require_backend()
    frame = bytes(frame)
    if len(frame) < HEADER_BYTES + CRC_BYTES:
        raise ValueError("Truncated A3R4 packet")
    magic, profile, width, height, scale, offset, flags, caption_len = HEADER.unpack_from(frame)
    if magic != MAGIC:
        raise ValueError(f"Wrong A3R4 magic {magic!r}")
    if profile not in PROFILES:
        raise ValueError(f"Unknown A3R4 profile {profile}")
    if min(width, height) <= 0:
        raise ValueError("Invalid A3R4 geometry")
    body_start = HEADER_BYTES
    caption_end = body_start + caption_len
    if caption_end > len(frame) - CRC_BYTES:
        raise ValueError("A3R4 caption overruns the frame")
    payload_end = len(frame) - CRC_BYTES
    if CRC.unpack_from(frame, payload_end)[0] != zlib.crc32(frame[:payload_end]) & 0xFFFFFFFF:
        raise ValueError("A3R4 CRC32 mismatch")
    caption = _decode_caption(frame[body_start:caption_end], flags)
    meta = _meta(profile, width, height, scale, offset, caption)
    if offset == 0:
        if scale != 0.0 or caption_end != payload_end:
            raise ValueError("A3R4 text-only packet carries content bytes")
        zeros = np.zeros(K, dtype="int64")
        return meta, np.zeros(K, dtype="<f4"), zeros
    if not -127 <= offset <= -1:
        raise ValueError("Invalid A3R4 symbol-table offset")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid A3R4 scale")
    entries = -2 * offset + 1
    cdf_end = caption_end + 2 * entries
    if cdf_end > payload_end:
        raise ValueError("A3R4 CDF overruns the frame")
    interior = np.frombuffer(frame[caption_end:cdf_end], dtype="<u2").tolist()
    table = [0, *interior, 65536]
    if any(b <= a for a, b in zip(table, table[1:])):
        raise ValueError("A3R4 CDF must be strictly increasing")
    payload = frame[cdf_end:payload_end]
    if not payload:
        raise ValueError("A3R4 content packet without an rANS string")
    codes = np.asarray(ANS.RansDecoder().decode_with_indexes(
        payload, [0] * K, [table], [len(table)], [offset]), dtype="int64")
    if len(codes) != K:
        raise ValueError("A3R4 rANS string does not hold K symbols")
    return meta, (codes.astype("float64") * scale).astype("<f4"), codes


# ------------------------------------------------------------------------- layout
A3R3_PREFIX = struct.Struct("<4sHH")
A3R3_CHECKSUM = 32


def segments(frame):
    """Return the byte accounting of an A3R4 frame (no rANS decoding)."""
    frame = bytes(frame)
    magic, profile, width, height, scale, offset, flags, caption_len = HEADER.unpack_from(frame)
    if magic != MAGIC:
        raise ValueError("Not an A3R4 frame")
    start = HEADER_BYTES
    caption = start + caption_len
    entries = 0 if offset == 0 else -2 * offset + 1
    cdf = caption + 2 * entries
    payload_end = len(frame) - CRC_BYTES
    if cdf > payload_end:
        raise ValueError("A3R4 layout overrun")
    return dict(frame_bytes=len(frame), header_bytes=HEADER_BYTES, caption_bytes=caption_len,
                caption_raw_bytes=0, cdf_bytes=cdf - caption, rans_payload_bytes=payload_end - cdf,
                crc32_bytes=CRC_BYTES, profile_id=profile, width=width, height=height,
                scale=scale, offset=offset, flags=flags,
                installed_bytes=len(frame) + ENVELOPE_BYTES)


def a3r3_segments(frame):
    """Return the byte accounting of a legacy A3R3 frame."""
    frame = bytes(frame)
    if len(frame) < A3R3_PREFIX.size + A3R3_CHECKSUM:
        raise ValueError("Truncated A3R3 frame")
    magic, header_len, cdf_len = A3R3_PREFIX.unpack_from(frame)
    if magic != b"A3R3":
        raise ValueError(f"Expected A3R3, got {magic!r}")
    header_end = A3R3_PREFIX.size + header_len
    cdf_end = header_end + cdf_len
    payload_end = len(frame) - A3R3_CHECKSUM
    if cdf_end > payload_end:
        raise ValueError("A3R3 layout overrun")
    return dict(frame_bytes=len(frame), prefix_bytes=A3R3_PREFIX.size,
                compressed_header_bytes=header_len, cdf_bytes=cdf_len,
                rans_payload_bytes=payload_end - cdf_end, sha256_bytes=A3R3_CHECKSUM,
                installed_bytes=len(frame) + ENVELOPE_BYTES,
                header=json.loads(zlib.decompress(frame[A3R3_PREFIX.size:header_end])),
                cdf=np.frombuffer(zlib.decompress(frame[header_end:cdf_end]), dtype="<u4").tolist(),
                payload=frame[cdf_end:payload_end])


def reframe(a3r3):
    """Re-container an A3R3 packet as A3R4 with the rANS string copied verbatim."""
    parts = a3r3_segments(a3r3)
    meta = parts["header"]
    width, height = _from_meta(meta)
    offset = int(meta["offset"])
    scale = float(meta["scale"])
    table = parts["cdf"]
    if len(table) != -2 * offset + 3 or table[0] != 0 or table[-1] != 65536:
        raise ValueError("Legacy A3R3 CDF endpoints are not A3R4-compatible")
    if any(not 0 < v < 65536 for v in table[1:-1]):
        raise ValueError("Legacy A3R3 CDF interior does not fit uint16")
    body, flags = _encode_caption(meta["caption"])
    data = (HEADER.pack(MAGIC, PROFILE_ID, width, height, scale, offset, flags, len(body)) + body
            + np.asarray(table[1:-1], dtype="<u2").tobytes() + parts["payload"])
    return data + CRC.pack(zlib.crc32(data) & 0xFFFFFFFF)


# ---------------------------------------------------------------------------- CLI
def _self_test():
    require_backend()
    import numpy as _np

    rng = _np.random.default_rng(20261208)
    report = {"cases": []}
    meta = dict(PROFILES[PROFILE_ID], size=K, bits=32, width=768, height=512,
                source_width=768, source_height=512, caption="A synthetic self-test caption with punctuation, commas, and dots." * 1)

    for offset, alpha in ((-1, 0.35), (-1, 0.02), (-4, 0.6), (-16, 1.0), (-127, 0.4)):
        radius = -offset
        symbols = 2 * radius + 1
        pmf = _np.abs(rng.normal(0, alpha, 2 * radius + 2)) + 1e-3
        pmf = pmf / pmf.sum()
        cdf = CXX.pmf_to_quantized_cdf(pmf.tolist(), 16)
        codes = _np.clip(_np.rint(rng.normal(0, alpha * 0.7, K)), offset, -offset).astype("int64")
        # every symbol of the table must be exercised at least once
        codes[:symbols] = _np.arange(-radius, radius + 1)
        scale = float(2.3456789012345678)
        frame = pack(meta, codes, scale, cdf, offset)
        out_meta, vector = decode(frame)
        rebuilt = (codes.astype("float64") * scale).astype("<f4")
        assert _np.array_equal(vector, rebuilt), "vector mismatch"
        assert out_meta["caption"] == meta["caption"]
        assert out_meta["scale"] == scale and out_meta["offset"] == offset
        part = segments(frame)
        assert part["frame_bytes"] == len(frame)
        assert part["rans_payload_bytes"] > 0
        report["cases"].append(dict(offset=offset, symbols=symbols, frame_bytes=len(frame),
                                    payload_bytes=part["rans_payload_bytes"],
                                    cdf_bytes=part["cdf_bytes"],
                                    caption_bytes=part["caption_bytes"],
                                    nonzero=int(_np.count_nonzero(codes)), exact=True))

    # text-only anchor
    text = pack_text(meta)
    tmeta, tvec = decode(text)
    assert tvec.shape == (K,) and not tvec.any()
    assert tmeta["offset"] == 0 and tmeta["scale"] == 0.0
    assert segments(text)["rans_payload_bytes"] == 0
    report["text_only"] = dict(frame_bytes=len(text), caption_bytes=segments(text)["caption_bytes"])

    # corruptions must be rejected
    good = pack(meta, _np.clip(_np.rint(rng.normal(0, .3, K)), -2, 2).astype("int64"), 1.5,
                CXX.pmf_to_quantized_cdf([.20, .30, .25, .15, .07, .03], 16), -2)
    rejections = {}
    for name, blob in (("bitflip", good[:-1] + bytes([good[-1] ^ 0xFF])),
                       ("truncated", good[:-3]),
                       ("magic", b"XXXX" + good[4:])):
        try:
            decode(blob)
        except ValueError:
            rejections[name] = True
        else:
            rejections[name] = False
    assert all(rejections.values()), rejections
    report["rejections"] = rejections
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--reframe", type=Path, help="Archived A3R3 fit directory (contains <source>-<tag>/content.bin)")
    parser.add_argument("--sources", nargs="+", default=None)
    parser.add_argument("--tag", default="R015")
    parser.add_argument("--output", type=Path, help="CSV written by --reframe")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
        return
    if args.reframe:
        import csv
        rows = []
        sources = args.sources or sorted({p.name.rsplit("-", 1)[0] for p in args.reframe.iterdir()
                                          if (p / "content.bin").is_file()})
        for source in sources:
            folder = args.reframe / f"{source}-{args.tag}"
            legacy = (folder / "content.bin").read_bytes()
            reference = np.load(folder / "reference.npy", allow_pickle=False)
            before = a3r3_segments(legacy)
            upgraded = reframe(legacy)
            after = segments(upgraded)
            meta3, decoded3 = _legacy_decode(legacy)
            meta4, decoded4 = decode(upgraded)
            delta = float(np.max(np.abs(decoded3.astype("float64") - decoded4.astype("float64"))))
            rows.append(dict(
                source=source, tag=args.tag,
                a3r3_frame_bytes=before["frame_bytes"], a3r3_installed_bytes=before["installed_bytes"],
                a3r3_header_bytes=before["compressed_header_bytes"], a3r3_cdf_bytes=before["cdf_bytes"],
                a3r3_payload_bytes=before["rans_payload_bytes"], a3r3_sha256_bytes=before["sha256_bytes"],
                a3r4_frame_bytes=after["frame_bytes"], a3r4_installed_bytes=after["installed_bytes"],
                a3r4_header_bytes=after["header_bytes"], a3r4_caption_bytes=after["caption_bytes"],
                a3r4_cdf_bytes=after["cdf_bytes"], a3r4_payload_bytes=after["rans_payload_bytes"],
                saved_bytes=before["installed_bytes"] - after["installed_bytes"],
                saved_bpp=(8 * (before["installed_bytes"] - after["installed_bytes"])) / KODAK24_PIXELS,
                payload_identical=before["payload"] == upgraded[
                    len(upgraded) - CRC_BYTES - after["rans_payload_bytes"]:len(upgraded) - CRC_BYTES],
                cdf_identical=before["cdf"] == [0, *np.frombuffer(
                    upgraded[after["header_bytes"] + after["caption_bytes"]:
                            after["header_bytes"] + after["caption_bytes"] + 2 * (-2 * int(meta4["offset"]) + 1)],
                    dtype="<u2").tolist(), 65536],
                caption_identical=meta3["caption"] == meta4["caption"],
                metadata_identical=_comparable(meta3) == _comparable(meta4),
                max_abs_error=delta, max_abs_error_vs_reference=float(np.max(np.abs(reference - decoded4))),
                a3r3_sha256=sha(legacy), a3r4_sha256=sha(upgraded)))
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(f"wrote {args.output}", file=sys.stderr)
        return
    parser.error("choose --self-test or --reframe")


def _comparable(meta):
    keys = ("shared_model", "rank", "projection_seed", "denoise_steps", "seed", "bits", "size",
            "width", "height", "source_width", "source_height", "scale", "offset", "caption")
    return {k: meta.get(k) for k in keys}


def _legacy_decode(frame):
    """Minimal A3R3 decoder so the reframe test does not need the A3 driver modules."""
    require_backend()
    parts = a3r3_segments(frame)
    meta = parts["header"]
    offset, table = meta["offset"], parts["cdf"]
    codes = ANS.RansDecoder().decode_with_indexes(
        parts["payload"], [0] * meta["size"], [table], [len(table)], [offset])
    return meta, (np.asarray(codes, dtype="float64") * meta["scale"]).astype("<f4")


if __name__ == "__main__":
    main()
