"""Compare A3R5 renders with the bicubic WebP decoded from their physical packets."""
import argparse
from itertools import groupby
import json
from pathlib import Path
from statistics import fmean
import subprocess
import sys
from types import SimpleNamespace

from PIL import Image, ImageDraw

from a3r5 import read
from review_v2 import collect, key, load, pixels, sha, write


def contact_sheet(out, anchors, renders, scheme):
    rows = sorted((r for r in renders if r["scheme"] == scheme and r["tag"] in {"R015", "R220"}),
                  key=lambda r: (r["source"], r["tag"], r["style"]))
    if not rows:
        return
    canvas = Image.new("RGB", (795, 27 + 159 * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    for col, title in enumerate(("Source", "Decoded WebP anchor", scheme)):
        draw.text((110 + col * 227, 6), title, fill="#213044")
    for index, r in enumerate(rows):
        y = 27 + index * 159
        draw.multiline_text((5, y + 8), "\n".join((r["source"], r["tag"], r["style"])), fill="#213044")
        anchor = anchors[r["source"], r["tag"]]
        for col, source in enumerate((r["reference"], anchor["image"], r["image"])):
            with Image.open(source) as im:
                im.thumbnail((223, 151), Image.Resampling.LANCZOS)
                canvas.paste(im.convert("RGB"), (109 + col * 227, y))
    canvas.save(out / f"fig_{scheme}_vs_decoded_anchor.jpg", quality=87, optimize=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cloud", "streams", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--style", help="Run frozen CPU evaluation of this target on an anchor and matched generation")
    p.add_argument("--source", default="kodim03")
    p.add_argument("--rate", default="R015")
    p.add_argument("--scheme", default="A3R5_sigma085")
    a = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "results/A7/ultralow-efficiency"))
    from codec_a3r4_compact import read as independent_read

    def decode(frame):
        parsed = independent_read(frame)
        return parsed.meta, parsed.vector

    wire = {key(r): r for r in json.loads(Path(__file__).with_name("a3r5-wire-audit.json").read_text())}
    refs = root / "experiments/kodak_style_routes/full24/input/sources"
    history = load(root / "work/weekly-1210-fr/upstream/stage1_pilot/S0_baseline/scores.csv")
    pins = {r["source"]: r["reference_sha256"] for r in history}
    anchors, rows = {}, []
    for (source, rate), stream_rows in groupby(sorted(wire.values(), key=key), key=lambda r: (r["source"], r["tag"])):
        group = list(stream_rows)
        info, thumb = None, None
        for item in group:
            packet = a.streams / item["stream"]
            _, _, decoded, details = read(packet, SimpleNamespace(decode=decode))
            if (details["stream_sha256"] != item["stream_sha256"] or
                    details["thumbnail_rgb_sha256"] != group[0]["thumbnail_rgb_sha256"]):
                raise ValueError(f"Unmatched stream or thumbnail digest: {packet}")
            thumb, info = decoded, details
        reference = refs / f"{source}.png"
        if sha(reference) != pins[source]:
            raise ValueError(f"Original did not match reference pin: {reference}")
        image = a.out / "decoded-anchors" / f"{source}-{rate}.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        thumb.save(image)
        anchor = dict(source=source, tag=rate, image=str(image.resolve()), image_sha256=sha(image),
                      reference=str(reference.resolve()), reference_sha256=pins[source],
                      webp_bytes=info["webp_bytes"], webp_sha256=info["webp_sha256"],
                      **pixels(reference, image))
        anchors[source, rate] = anchor
    write(a.out / "anchor-only-pixel-scores.csv", list(anchors.values()))
    renders, _ = collect(a.cloud, refs, pins, wire)
    for r in renders:
        if not r["scheme"].startswith("A3R5"):
            continue
        anchor = anchors[r["source"], r["tag"]]
        versus_anchor = pixels(Path(anchor["image"]), Path(r["image"]))
        result = {k: r[k] for k in ("scheme", "source", "tag", "style", "image_sha256", "installed_bytes")}
        for metric in ("psnr_db", "ssim"):
            result[f"render_vs_original_{metric}"] = r[metric]
            result[f"anchor_vs_original_{metric}"] = anchor[metric]
            result[f"render_vs_anchor_{metric}"] = versus_anchor[metric]
            result[f"render_minus_anchor_{metric}"] = r[metric] - anchor[metric]
        result["anchor_image_sha256"] = anchor["image_sha256"]
        rows.append(result)
    write(a.out / "render-vs-decoded-anchor.csv", rows)
    contact_sheet(a.out, anchors, renders, a.scheme)
    aggregate = []
    metrics = [k for k in rows[0] if k.endswith(("psnr_db", "ssim"))] if rows else []
    for (scheme, rate), grouped in groupby(sorted(rows, key=lambda r: (r["scheme"], r["tag"])),
                                          key=lambda r: (r["scheme"], r["tag"])):
        group = list(grouped)
        sources = {r["source"] for r in group}
        aggregate.append(dict(scheme=scheme, tag=rate, images=len(group), sources=len(sources),
                              **{m: fmean(fmean(r[m] for r in group if r["source"] == source)
                                          for source in sorted(sources)) for m in metrics}))
    write(a.out / "anchor-comparison-by-rate.csv", aggregate)
    matched_keys = {(r["source"], r["tag"]) for r in rows}
    print(json.dumps(dict(anchor_cells=len(anchors), evaluated_renders=len(rows), matched_anchor_cells=len(matched_keys),
                          matched_sources=len({k[0] for k in matched_keys}),
                          matched_anchor_mean_psnr=fmean(anchors[k]["psnr_db"] for k in matched_keys) if rows else None,
                          matched_anchor_mean_ssim=fmean(anchors[k]["ssim"] for k in matched_keys) if rows else None)))
    if not a.style:
        return
    matched = [r for r in renders if r["scheme"] == a.scheme and key(r) == (a.source, a.rate, a.style)]
    if len(matched) != 1:
        raise ValueError("Requested generated style control image has not been downloaded")
    fields = "id source tag style image image_sha256 reference reference_sha256".split()
    for role, r in (("anchor", anchors[a.source, a.rate]), ("render", matched[0])):
        folder = a.out / "frozen-style" / role
        folder.mkdir(parents=True, exist_ok=True)
        record = dict(r, id=f"{role}/{a.source}/{a.rate}/{a.style}", style=a.style)
        inventory, points = folder / "inputs.csv", folder / "scores.csv"
        write(inventory, [{k:record[k] for k in fields}])
        if not points.is_file():
            subprocess.run([sys.executable, "-B", str(root / "results/A7/ultralow-efficiency/score_local_backends.py"),
                            "--input", str(inventory), "--asset-root", str(root), "--output", str(points),
                            "--device", "cpu"], check=True)
        receipt = json.loads((folder / "official_nr_receipt.json").read_text())
        if receipt["inputs_sha256"] != sha(inventory) or receipt["points_sha256"] != sha(points):
            raise ValueError(f"Frozen receipt did not match {role}")


if __name__ == "__main__":
    main()


