"""Produce the A6 VTM ultra-low-rate points (3 families x 4 QPs x 24 sources = 288).

Gate 0 (scripts/gate0.py) must pass first: the frozen chain reproduces archived
s0.25_qp46 streams byte-exactly.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vtm_common import (  # noqa: E402
    ASSETS, FAMILY_ORDER, QPS, ROOT, SOURCES, WORK, content_size,
    encode_variant, load_protocol, load_reference_rows, sha_file, sha,
)

KODIM01_SHA = "a56e27cbf5f843c048b6af1d6e090760e9c92fadba88b7dee0205918a37523bd"
COLUMNS = [
    "source", "codec", "family", "setting", "image", "reference", "stream",
    "bitstream_bytes", "bpp", "sha256", "bitstream_sha256", "reference_sha256",
    "width", "height", "encoded_width", "encoded_height", "container_header_bytes",
    "vtm_payload_bytes", "track_a_protocol", "base_codec", "variant",
    "encoder_sha256", "decoder_sha256", "config_sha256", "ffmpeg_sha256", "qp",
]


def preflight(protocol: dict, reference_rows: dict) -> dict:
    evidence = {}
    for source in SOURCES:
        path = ROOT / "experiments" / "kodak_style_routes" / "full24" / "input" / "sources" / f"{source}.png"
        if not path.is_file():
            raise SystemExit(f"missing source: {path}")
        digest = sha_file(path)
        expected = reference_rows[source]["reference_sha256"]
        if digest != expected:
            raise SystemExit(f"source checksum mismatch {source}: {digest} != {expected}")
        evidence[source] = digest
    if evidence["kodim01"] != KODIM01_SHA:
        raise SystemExit(f"kodim01 checksum is not the pinned value: {evidence['kodim01']}")
    for field in ("encoder", "decoder", "config", "ffmpeg"):
        if sha_file(protocol[field]) != protocol[field + "_sha256"]:
            raise SystemExit(f"toolchain checksum mismatch: {field}")
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()

    protocol = load_protocol()
    reference_rows = load_reference_rows()
    print(f"preflight: 24 sources verified, toolchain verified", flush=True)
    preflight(protocol, reference_rows)

    tasks = []
    for source in SOURCES:
        for family in FAMILY_ORDER:
            for qp in QPS:
                tasks.append((source, family, qp))
    print(f"encoding {len(tasks)} variants with --jobs {args.jobs}", flush=True)

    # sizes come from the original orientation; resolve once per source
    sizes = {}
    from PIL import Image
    for source in SOURCES:
        with Image.open(ROOT / "experiments" / "kodak_style_routes" / "full24" / "input"
                        / "sources" / f"{source}.png") as im:
            sizes[source] = im.size

    rows = []
    failure = None
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(encode_variant, source,
                        content_size(family, sizes[source]), qp, protocol,
                        ASSETS / f"{family}_qp{qp}"): (source, family, qp)
            for source, family, qp in tasks
        }
        done = 0
        for future in as_completed(futures):
            source, family, qp = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001 - report and stop
                failure = f"{source} {family} qp{qp}: {exc}"
                for pending in futures:
                    pending.cancel()
                break
            setting = f"{family}_qp{qp}"
            row = dict(
                source=source,
                codec="vtm_yuv444_resampled",
                family=family,
                setting=setting,
                image=result["image"].relative_to(WORK).as_posix(),
                reference=f"experiments/kodak_style_routes/full24/input/sources/{source}.png",
                stream=result["stream"].relative_to(WORK).as_posix(),
                bitstream_bytes=result["bitstream_bytes"],
                bpp=repr(result["bpp"]),
                sha256=result["sha256"],
                bitstream_sha256=result["bitstream_sha256"],
                reference_sha256=result["reference_sha256"],
                width=result["width"],
                height=result["height"],
                encoded_width=result["encoded_width"],
                encoded_height=result["encoded_height"],
                container_header_bytes=result["container_header_bytes"],
                vtm_payload_bytes=result["vtm_payload_bytes"],
                track_a_protocol=result["track_a_protocol"],
                base_codec="vtm_yuv444",
                variant="a6_ultralow",
                encoder_sha256=protocol["encoder_sha256"],
                decoder_sha256=protocol["decoder_sha256"],
                config_sha256=protocol["config_sha256"],
                ffmpeg_sha256=protocol["ffmpeg_sha256"],
                qp=qp,
            )
            # internal consistency, re-read from disk
            stored = (WORK / row["stream"]).read_bytes()
            payload_bytes = int(row["vtm_payload_bytes"])
            assert len(stored) == int(row["bitstream_bytes"]) == 4 + payload_bytes, row
            assert len(stored) == row["bitstream_bytes"]
            assert sha(stored) == row["bitstream_sha256"]
            assert stored[4:].startswith((b"\0\0\x01", b"\0\0\0\x01")), "payload lacks Annex-B start code"
            recalculated = row["bitstream_bytes"] * 8 / (row["width"] * row["height"])
            assert recalculated == float(row["bpp"]), (recalculated, row["bpp"])
            assert (WORK / row["image"]).read_bytes()
            rows.append(row)
            done += 1
            if done % 24 == 0:
                print(f"  {done}/{len(tasks)} done", flush=True)

    if failure:
        Path(WORK / "run_failure.txt").write_text(failure + "\n", encoding="utf-8")
        print("FAILED:", failure)
        return 1

    order = {name: index for index, name in enumerate(FAMILY_ORDER)}
    rows.sort(key=lambda r: (int(r["source"][5:]), order[r["family"]], r["qp"]))
    if len(rows) != 288:
        raise SystemExit(f"expected 288 rows, got {len(rows)}")

    pending = WORK / "baselines_vtm_ultralow.csv.tmp"
    with open(pending, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    pending.replace(WORK / "baselines_vtm_ultralow.csv")
    (WORK / "manifest_ultralow.json").write_text(
        json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} rows -> {WORK / 'baselines_vtm_ultralow.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
