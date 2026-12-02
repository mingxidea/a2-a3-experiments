"""Audit incremental and final A3 new-ten rows against receiver artifacts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
import zlib

HERE = Path(__file__).resolve().parent
LEGACY = HERE.parent / "rd-k32768"
WIRE = struct.Struct(">BI")
PREFIX = struct.Struct("<4sHH")
STYLE_IDS = "3D_Chibi American_Cartoon Chinese_Ink Clay_Toy Fabric Ghibli Irasutoya Jojo LEGO Line Macaron Oil_Painting Origami Paper_Cutting Picasso Pixel Poly Pop_Art Rick_Morty Snoopy Van_Gogh Vector".split()
STYLES = set("Vector Pop_Art LEGO Line Poly Origami Oil_Painting 3D_Chibi Rick_Morty Ghibli".split())
SOURCES = {"kodim03", "kodim13", "kodim23"}
TAGS = {"R020", "R035", "R055", "R080", "R120", "R160", "R220"}
PHASES = {"main": (b"A3R2", TAGS), "header-ablation/a3r2/r020": (b"A3R2", {"R020"}),
          "header-ablation/r020": (b"A3R3", {"R020"})}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def wire(data):
    pos = 0
    parts = []
    while pos < len(data):
        kind, size = WIRE.unpack_from(data, pos)
        pos += WIRE.size
        if pos + size > len(data):
            raise ValueError("Invalid wire segment")
        parts.append((kind, data[pos:pos+size]))
        pos += size
    return parts


def validate_row(row, phase, magic):
    image = (HERE / row["image"]).read_bytes()
    receipt = (HERE / row["receipt"]).read_bytes()
    generation = json.loads(receipt)
    expected = dict(seed=42, denoise_steps=30, sigma=1, cfg=4, native_cfg=True, anchor_sha256=None,
                    content_gain=1, style_gain=1, source_id=row["key"], style_id=row["style"],
                    output_sha256=row["image_sha256"], style_sha256=row["style_sha256"],
                    output_size=[row["width"], row["height"]])
    assert all(generation[key] == value for key, value in expected.items()), row["image"]
    assert sha(image) == expected["output_sha256"] and sha(receipt) == row["receipt_sha256"]
    stream = HERE / row["stream"]
    warm = stream.read_bytes()
    cold = stream.with_name(stream.name.replace(".installed.bin", ".first-use.bin")).read_bytes()
    (content_kind, frame), (request_kind, request) = wire(warm)
    assert content_kind == 1 and request_kind == 3 and request == bytes([STYLE_IDS.index(row["style"])])
    cparts = wire(cold)
    assert len(cparts) == 3 and cparts[0] == (1, frame) and cparts[2] == (3, request)
    assert cparts[1][0] == 2 and sha(cparts[1][1]) == row["style_sha256"]
    assert frame.startswith(magic) and sha(frame[:-32]) == frame[-32:].hex()
    assert len(warm) == len(frame) + 11 and len(warm) == row["installed_bytes"]
    assert sha(warm) == row["stream_sha256"] and sha(frame) == row["content_frame_sha256"]
    assert row["max_abs_error"] == 0
    pixels = row["width"] * row["height"]
    assert len(warm) * 8 / pixels == row["bpp"] < .24 and len(cold) * 8 / pixels == row["first_use_bpp"]
    if phase != "main":
        assert row["bpp"] <= .020 and len(warm) <= 983
    elif row["reused"]:
        original = LEGACY / "render" / "out" / row["key"] / (row["style"] + ".png")
        assert original.read_bytes() == image and original.with_suffix(".json").read_bytes() == receipt



def content_segments(frame):
    magic, header_size, cdf_size = PREFIX.unpack_from(frame)
    header_end = PREFIX.size + header_size
    cdf_end = header_end + cdf_size
    assert cdf_end + 40 <= len(frame) and sha(frame[:-32]) == frame[-32:].hex()
    return magic, frame[PREFIX.size:header_end], frame[header_end:cdf_end], frame[cdf_end:-32]


def validate_reframes(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {(row["source"], row["tag"]) for row in rows} == {
        (source, tag) for source in SOURCES for tag in TAGS}
    for row in rows:
        source, tag = row["source"], row["tag"]
        original = (LEGACY / "fit" / f"{source}-{tag}" / "content.bin").read_bytes()
        compact = (HERE / row["compact_packet"]).read_bytes()
        a, ha, ca, pa = content_segments(original)
        b, hb, cb, pb = content_segments(compact)
        assert a == b"A3R2" and b == b"A3R3"
        assert (ha, ca, pa) == (zlib.decompress(hb), cb, pb)
        assert sha(original) == row["a3r2_sha256"] and sha(compact) == row["a3r3_sha256"]
        assert len(ha) - len(hb) == len(original) - len(compact) == int(row["header_saved_bytes"])
        assert int(row["max_abs_error"]) == 0
    return len(rows)


def validate_refits(require_complete):
    successful = {}
    for format in ("a3r2", "a3r3"):
        root = HERE / "header-ablation"
        if format == "a3r2":
            root /= format
        for source in SOURCES:
            directory = root / "fit" / f"{source}-R020"
            record_path = directory / "training.json"
            if not record_path.is_file() or not (directory / "content.bin").is_file():
                assert not require_complete, (format, source)
                continue
            data = json.loads(record_path.read_bytes())
            frame = (directory / "content.bin").read_bytes()
            version, hdr, cdf, payload = content_segments(frame)
            assert version == format.upper().encode()
            header_bytes = len(hdr)
            if format == "a3r3":
                hdr = zlib.decompress(hdr)
            meta = json.loads(hdr)
            measured = 8 * (len(frame) + 11) / (meta["source_width"] * meta["source_height"])
            assert measured == data["measured_bpp"] <= .020
            assert data["steps"] == 80 and data["target"] == .020
            assert [c["step"] for c in data["candidates"]] == [40, 60, 80]
            successful[format, source] = dict(installed_bytes=len(frame)+11, header_bytes=header_bytes,
                                             rans_payload_bytes=len(payload), initial_theta=data["initial_theta_sha256"],
                                             lambda_rate=data["lambda_rate"])
    for source in SOURCES:
        a2 = successful.get(("a3r2", source))
        a3 = successful.get(("a3r3", source))
        if a2 and a3:
            assert a2["initial_theta"] == a3["initial_theta"] and a2["lambda_rate"] == a3["lambda_rate"]
    return {f"{format}/{source}": value for (format, source), value in successful.items()}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    summary = {}
    for phase, (magic, tags) in PHASES.items():
        path = HERE / phase / "rows.json"
        rows = json.loads(path.read_bytes()) if path.is_file() else []
        expected = {(source, tag, style) for source in SOURCES for tag in tags for style in STYLES}
        keys = {(row["source"], row["tag"], row["style"]) for row in rows}
        assert len(rows) == len(keys) and keys <= expected
        if args.require_complete:
            assert keys == expected, phase
        for row in rows:
            validate_row(row, phase, magic)
        reused = sum(row["reused"] for row in rows)
        assert reused <= 42
        summary[phase] = dict(verified=len(rows), expected=len(expected), reused=reused)
    path = HERE / "header-ablation/same-content.csv"
    if path.is_file():
        summary["same_content_reframes"] = validate_reframes(path)
    elif args.require_complete:
        raise FileNotFoundError(path)
    summary["refits"] = validate_refits(args.require_complete)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
