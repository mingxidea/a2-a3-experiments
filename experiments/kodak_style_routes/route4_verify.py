"""Verify the route 4 product grid, PNG receipts and its standalone replay bundles."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import zipfile

from PIL import Image

HERE = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(p):
    record = json.loads(p.with_suffix(".json").read_bytes())
    png = p.read_bytes()
    if sha(png) != record["output_sha256"]:
        raise ValueError(f"Invalid rendered image checksum: {p}")
    with Image.open(BytesIO(png), formats=("PNG",)) as image:
        if list(image.size) != record["output_size"] or image.size != (record["width"], record["height"]):
            raise ValueError(f"Invalid rendered image geometry: {p}")
        image.verify()
    with zipfile.ZipFile(p.with_suffix(".zip")) as z:
        if json.loads(z.read("generation.json")) != record:
            raise ValueError(f"ZIP and displayed receipts differ: {p}")
        digest_keys = {"content.vup": "content_sha256", "style.vup": "style_sha256"}
        if record["anchor_sha256"]:
            digest_keys["source.png"] = "anchor_sha256"
        if sorted(z.namelist()) != sorted(["generation.json", *digest_keys]):
            raise ValueError(f"Unexpected packet archive members: {p}")
        for name, key in digest_keys.items():
            if sha(z.read(name)) != record[key]:
                raise ValueError(f"ZIP checksum mismatch for {name}: {p}")
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE / "out/route4")
    p.add_argument("--input", type=Path, default=HERE / "input")
    a = p.parse_args()
    manifest = json.loads((a.input / "manifest.json").read_bytes())
    sources = {item["id"]: item for item in manifest["sources"]}
    styles = {item["id"]: item for item in manifest["styles"]}
    expected = {(source, style) for source in sources for style in styles}
    actual = {(p.parent.name, p.stem) for p in a.root.glob("kodim*/*.png")}
    if actual != expected:
        raise ValueError(f"Missing {sorted(expected - actual)}, unexpected {sorted(actual - expected)}")
    rows = []
    for source, style in sorted(expected):
        path = a.root / source / f"{style}.png"
        record = verify(path)
        row = sources[source]
        if (record["arm"] != "both" or record["layers"] != 240
                or record["source_id"] != source or record["style_id"] != style
                or record["content_gain"] <= 0 or record["style_gain"] <= 0
                or record["style_sha256"] != styles[style]["bank_sha256"]
                or record["content_sha256"] != sha((a.input / "content" / f"{source}.vup").read_bytes())
                or (record["anchor_sha256"] and record["anchor_sha256"] != row["sha256"])):
            raise ValueError(f"Unexpected provenance: {path}")
        rows.append(record)
    controls = [verify(p) for p in sorted((a.root / "controls").rglob("*.png"))]
    products = {(row["source_id"], row["style_id"]): row for row in rows}
    for control in controls:
        base = products[control["source_id"], control["style_id"]]
        expected_gains = {"off": (0, 0), "content_only": (base["content_gain"], 0),
                          "style_only": (0, base["style_gain"])}
        gains = control["content_gain"], control["style_gain"]
        same_keys = "seed", "sigma", "sampler", "caption", "positive_prompt", "cfg", "denoise_steps"
        if gains != expected_gains[control["arm"]] or any(control.get(k) != base.get(k) for k in same_keys):
            raise ValueError(f"Unmatched control: {control['source_id']} {control['style_id']} {control['arm']}")
    summary = {"verified_images": len(rows), "verified_controls": len(controls),
               "distinct_png_hashes": len({row["output_sha256"] for row in rows})}
    (a.root / "verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
