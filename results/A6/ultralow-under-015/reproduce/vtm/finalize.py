"""Aggregate coverage, re-validate the CSV against disk, and emit receipt.json."""
from __future__ import annotations

import csv
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image  # noqa: E402

from vtm_common import (  # noqa: E402
    FAMILIES, FAMILY_ORDER, QPS, WORK, load_protocol, sha_file, sha,
)

CSV_NAME = "baselines_vtm_ultralow.csv"
COVERAGE_NAME = "baselines_vtm_ultralow_coverage.csv"
THRESHOLDS = (0.005, 0.0075, 0.010, 0.015)


def main() -> int:
    csv_path = WORK / CSV_NAME
    with open(csv_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    protocol = load_protocol()

    # ---- re-validate every row against the files on disk -------------------
    problems = []
    for row in rows:
        stream = WORK / row["stream"]
        image = WORK / row["image"]
        if not stream.is_file() or not image.is_file():
            problems.append(f"missing asset {row['stream']} / {row['image']}")
            continue
        blob = stream.read_bytes()
        if len(blob) != int(row["bitstream_bytes"]):
            problems.append(f"{row['setting']}/{row['source']}: size mismatch")
        if len(blob) != 4 + int(row["vtm_payload_bytes"]):
            problems.append(f"{row['setting']}/{row['source']}: container math")
        if sha(blob) != row["bitstream_sha256"]:
            problems.append(f"{row['setting']}/{row['source']}: bitstream sha mismatch")
        if sha_file(image) != row["sha256"]:
            problems.append(f"{row['setting']}/{row['source']}: png sha mismatch")
        if not blob[4:].startswith((b"\0\0\x01", b"\0\0\0\x01")):
            problems.append(f"{row['setting']}/{row['source']}: no Annex-B start code")
        expected_bpp = int(row["bitstream_bytes"]) * 8 / (int(row["width"]) * int(row["height"]))
        if abs(expected_bpp - float(row["bpp"])) > 0:
            problems.append(f"{row['setting']}/{row['source']}: bpp inconsistent")
        with Image.open(image) as im:
            if im.size != (int(row["width"]), int(row["height"])):
                problems.append(f"{row['setting']}/{row['source']}: png size {im.size}")
        if (int(row["encoded_width"]), int(row["encoded_height"])) != \
                FAMILIES[row["family"]][0 if int(row["width"]) > int(row["height"]) else 1]:
            problems.append(f"{row['setting']}/{row['source']}: encoded size/orientation")
    if len(rows) != 288:
        problems.append(f"row count {len(rows)} != 288")
    if problems:
        print("VALIDATION FAILED", *problems[:20], sep="\n  ")
        return 1
    print(f"validated {len(rows)} rows against disk: size/sha/Annex-B/bpp/dims all consistent")

    # ---- coverage ----------------------------------------------------------
    coverage = []
    for family in FAMILY_ORDER:
        for qp in QPS:
            setting = f"{family}_qp{qp}"
            group = [r for r in rows if r["setting"] == setting]
            bpps = [float(r["bpp"]) for r in group]
            sizes = [int(r["bitstream_bytes"]) for r in group]
            entry = dict(
                setting=setting,
                qp=qp,
                encoded_width=FAMILIES[family][0][0],
                encoded_height=FAMILIES[family][0][1],
                n=len(group),
                bytes_min=min(sizes),
                bytes_max=max(sizes),
                bpp_min=repr(min(bpps)),
                bpp_max=repr(max(bpps)),
                bpp_mean=repr(sum(bpps) / len(bpps)),
            )
            for name, count in zip(("n_at_005", "n_at_0075", "n_at_010", "n_at_015"),
                                   (sum(b <= t for b in bpps) for t in THRESHOLDS)):
                entry[name] = count
            coverage.append(entry)
    columns = ["setting", "qp", "encoded_width", "encoded_height", "n", "bytes_min",
               "bytes_max", "bpp_min", "bpp_max", "bpp_mean", "n_at_005", "n_at_0075",
               "n_at_010", "n_at_015"]
    pending = WORK / (COVERAGE_NAME + ".tmp")
    with open(pending, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for entry in coverage:
            writer.writerow(entry)
    pending.replace(WORK / COVERAGE_NAME)

    header = "setting        qp  dims     bytes[min..max]  bpp[min..max]                    mean     005 0075 010 015"
    print(header)
    for e in coverage:
        print(f"{e['setting']:<14} {e['qp']:>2}  {e['encoded_width']}x{e['encoded_height']:<4} "
              f"{e['bytes_min']:>4}..{e['bytes_max']:<4}   "
              f"{float(e['bpp_min']):.6f}..{float(e['bpp_max']):.6f}  {float(e['bpp_mean']):.6f}  "
              f"{e['n_at_005']:>3} {e['n_at_0075']:>4} {e['n_at_010']:>3} {e['n_at_015']:>3}")

    full = [e["setting"] for e in coverage if e["n_at_005"] == 24]
    print("settings with n_at_005 == 24:", full or "NONE")
    best = min(coverage, key=lambda e: (e["n_at_005"] != 24, float(e["bpp_max"])))
    print("best (highest coverage, then lowest bpp_max):", best["setting"], best["bpp_max"])

    # ---- receipt -----------------------------------------------------------
    gate = json.loads((WORK / "gate0" / "gate0_report.json").read_text(encoding="utf-8"))
    ffmpeg = protocol["ffmpeg"]
    encoder_cmd = (
        f'"{protocol["encoder"]}" -c encoder.cfg -i input.yuv -b raw.bin '
        f'-wdt <content_w> -hgt <content_h> -q <qp> ' + " ".join(protocol["encoder_options"])
    )
    rgb_to_yuv = (
        f'"{ffmpeg}" -hide_banner -loglevel error -filter_threads 1 -f rawvideo '
        f'-video_size <content_w>x<content_h> -pixel_format rgb24 -i pipe:0 -frames:v 1 '
        f'-vf "{protocol["rgb_to_yuv"]}" -pix_fmt yuv444p -threads 1 -f rawvideo pipe:1'
    )
    yuv_to_rgb = (
        f'"{ffmpeg}" -hide_banner -loglevel error -filter_threads 1 -f rawvideo '
        f'-video_size <content_w>x<content_h> -pixel_format yuv444p -i pipe:0 -frames:v 1 '
        f'-vf "{protocol["yuv_to_rgb"]}" -pix_fmt rgb24 -threads 1 -c:v png '
        f'-f image2pipe pipe:1'
    )
    decoder_cmd = (f'"{protocol["decoder"]}" -b receiver.bin -o decoded.yuv '
                   + " ".join(protocol["decoder_options"]))
    receipt = dict(
        phase="A6",
        producer="work/a6/baselines/vtm/scripts/run_ultralow.py",
        what=("VTM 24.0 4:4:4 BT.709 resampled ultra-low-rate points for Kodak24: "
              "3 content-size families x 4 QPs x 24 sources = 288 encodes"),
        toolchain={
            "encoder": {"path": protocol["encoder"], "sha256": protocol["encoder_sha256"]},
            "decoder": {"path": protocol["decoder"], "sha256": protocol["decoder_sha256"]},
            "config": {"path": protocol["config"], "sha256": protocol["config_sha256"]},
            "ffmpeg": {"path": protocol["ffmpeg"], "sha256": protocol["ffmpeg_sha256"]},
            "verified_against": protocol["receipt_name"],
            "all_hashes_match": True,
        },
        versions={
            "python": sys.version.split()[0],
            "python_full": sys.version.replace("\n", " "),
            "pillow": Image.__version__,
            "platform": platform.platform(),
        },
        encoder_options=protocol["encoder_options"],
        decoder_options=protocol["decoder_options"],
        rgb_to_yuv=protocol["rgb_to_yuv"],
        yuv_to_rgb=protocol["yuv_to_rgb"],
        commands={
            "rgb24_to_yuv444p": rgb_to_yuv,
            "encode": encoder_cmd + "   (cwd = per-job scratch dir, config copied to encoder.cfg)",
            "decode": decoder_cmd + "   (receiver.bin = container[4:])",
            "yuv444p_to_rgb24_png": yuv_to_rgb,
            "persist_container": "struct.pack('<HH', orig_w, orig_h) + Annex-B payload",
            "driver": "python work/a6/baselines/vtm/scripts/run_ultralow.py --jobs 8",
            "gate0": "python work/a6/baselines/vtm/scripts/gate0.py",
            "aggregate": "python work/a6/baselines/vtm/scripts/finalize.py",
        },
        resampling={
            "library": f"Pillow {Image.__version__} Image.Resampling.BICUBIC",
            "downsample": "original RGB -> content size (BICUBIC)",
            "upsample": "decoded RGB (content size) -> original size (BICUBIC)",
        },
        families={
            "u128": {"landscape": "128x64", "portrait": "64x128"},
            "u96": {"landscape": "96x64", "portrait": "64x96"},
            "u64": {"landscape": "64x64", "portrait": "64x64"},
        },
        qps=list(QPS),
        gate0={
            "setting": "s0.25_qp46",
            "content_size_landscape": "192x128",
            "ground_truth": "work/a6/ref/extension_vtm_qp46.csv",
            "checks": gate["checks"],
            "result": "PASS" if all(c["PASS"] == "True" for c in gate["checks"]) else "FAIL",
        },
        outputs={
            "rows": len(rows),
            "settings": [e["setting"] for e in coverage],
            "assets": {"streams": len(rows), "pngs": len(rows)},
            "csv": str(WORK / CSV_NAME),
            "coverage": str(WORK / COVERAGE_NAME),
        },
        coverage=coverage,
        validation={"rows_checked": len(rows), "problems": problems,
                    "checks": ["bitstream_bytes", "container math 4+payload", "bitstream_sha256",
                               "png sha256", "Annex-B start code", "bpp == bytes*8/(w*h)",
                               "png dimensions", "orientation-matched content size"]},
        deviations=[
            "content 96 px wide is not a multiple of 64; the reference script's "
            "divisible-by-64 guard is therefore not applicable (it is only used for its own "
            "percent-scale settings) - nothing else changed",
        ],
    )
    (WORK / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("wrote", WORK / "receipt.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
