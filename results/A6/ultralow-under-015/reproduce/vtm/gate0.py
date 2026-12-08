"""Gate 0: prove the frozen chain is bit-exact against an already archived stream.

Re-encodes kodim01 / kodim13 / kodim24 at s0.25_qp46 (25 % BICUBIC, QP 46) and
requires the persisted container bytes AND the reconstructed PNG to match the
archived ground truth in work/a6/ref/extension_vtm_qp46.csv exactly.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vtm_common import (  # noqa: E402
    WORK, load_protocol, load_reference_rows, encode_variant, sha_file,
)

GATE_SOURCES = ("kodim01", "kodim13", "kodim24")
SCALE = 0.25
QP = 46
ARCHIVE = (Path(r"E:\SJTU\2026.9-2027.1\风格建模") / "results" / "A5" / "kodak24-pareto-8rate"
           / "extension-assets" / "vtm" / "s0.25_qp46")


def main() -> int:
    protocol = load_protocol()
    rows = load_reference_rows()
    out_dir = WORK / "gate0"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    report = []
    ok = True
    for source in GATE_SOURCES:
        expected = rows[source]
        width, height = int(expected["width"]), int(expected["height"])
        target = (round(width * SCALE), round(height * SCALE))
        assert target == (int(expected["encoded_width"]), int(expected["encoded_height"])), target
        result = encode_variant(source, target, QP, protocol, out_dir)
        container = (out_dir / f"{source}.bin").read_bytes()
        image_bytes = (out_dir / f"{source}.png").read_bytes()

        archived_bin = ARCHIVE / f"{source}.bin"
        archived_png = ARCHIVE / f"{source}.png"
        entry = dict(
            source=source,
            setting="s0.25_qp46",
            content_size=list(target),
            expected_bitstream_sha256=expected["bitstream_sha256"],
            actual_bitstream_sha256=result["bitstream_sha256"],
            expected_image_sha256=expected["sha256"],
            actual_image_sha256=result["sha256"],
            expected_bitstream_bytes=int(expected["bitstream_bytes"]),
            actual_bitstream_bytes=result["bitstream_bytes"],
            bitstream_bytes_match=str(int(expected["bitstream_bytes"]) == result["bitstream_bytes"]),
            bitstream_sha256_match=str(expected["bitstream_sha256"] == result["bitstream_sha256"]),
            image_sha256_match=str(expected["sha256"] == result["sha256"]),
        )
        if archived_bin.is_file():
            entry["local_archive_bin_sha256"] = sha_file(archived_bin)
            entry["local_archive_bin_match"] = str(archived_bin.read_bytes() == container)
        if archived_png.is_file():
            entry["local_archive_png_sha256"] = sha_file(archived_png)
            entry["local_archive_png_match"] = str(archived_png.read_bytes() == image_bytes)
        entry["PASS"] = str(entry["bitstream_sha256_match"] == "True"
                            and entry["image_sha256_match"] == "True"
                            and entry["bitstream_bytes_match"] == "True")
        entry["bpp"] = result["bpp"]
        report.append(entry)
        if entry["PASS"] != "True":
            ok = False

    (out_dir / "gate0_report.json").write_text(
        json.dumps({"scale": SCALE, "qp": QP, "protocol": protocol["receipt_name"],
                    "checks": report}, indent=2) + "\n", encoding="utf-8")

    for entry in report:
        print(f"{entry['source']} PASS={entry['PASS']}")
        print(f"  bitstream expected {entry['expected_bitstream_sha256']}")
        print(f"            actual {entry['actual_bitstream_sha256']}")
        print(f"  image     expected {entry['expected_image_sha256']}")
        print(f"            actual {entry['actual_image_sha256']}")
        if "local_archive_bin_match" in entry:
            print(f"  local archive bin match={entry['local_archive_bin_match']}"
                  f" png match={entry['local_archive_png_match']}")
    print("GATE0", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
