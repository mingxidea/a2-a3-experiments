"""Independently decode A3R2 packets and render frozen A2 receiver styles."""
import hashlib
import json

import numpy as np

import codec
from fit import ROOT, experiment_module, options, selected


def main():
    args = options(__doc__, render=True)
    experiment = experiment_module()
    experiment.WORK = ROOT
    experiment.unpack = codec.decode
    codec.initialize()
    sources, points = selected(args)
    base = ROOT / "render"
    inventory = base / "rows.json"
    rows = []
    for source in sources:
        for tag, target, _ in points:
            fit_dir = ROOT / "fit" / f"{source}-{tag}"
            record = json.loads((fit_dir / "training.json").read_bytes())
            frame = (fit_dir / "content.bin").read_bytes()
            expected = np.load(fit_dir / "reference.npy", allow_pickle=False)
            meta, decoded = codec.decode(frame)
            bpp = codec.measured_bpp(frame, meta)
            if (expected.dtype != np.dtype("<f4") or not np.array_equal(decoded, expected)
                    or bpp >= codec.RATE_CEILING or bpp != record["measured_bpp"]):
                raise ValueError(f"Packet verification failed on {source} {tag}")
            stream_rows = experiment.prepare("render", tag, source, experiment.STYLES, frame, expected)
            for row in stream_rows:
                if row["bpp"] != bpp or row["max_abs_error"] != 0:
                    raise RuntimeError(f"Wire measurement mismatch for {source} {tag}")
                row.update(target_bpp=target, selected_step=record["selected_step"], family="rd_k32768",
                           image=f"render/out/{row['key']}/{row['style']}.png")
            rows.extend(stream_rows)
    # Preserve the measured wire inventory while the receiver is still rendering.
    (base / "prepared.json").write_text(json.dumps(rows, indent=2))
    if not args.prepare_only:
        experiment.render("render", rows)
    previous = json.loads(inventory.read_bytes()) if inventory.is_file() else []
    combined = {(r["source"], r["tag"], r["style"]): r for r in previous}
    for row in rows:
        image = ROOT / row["image"]
        if image.is_file():
            receipt = json.loads(image.with_suffix(".json").read_bytes())
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            adapter = base / f"receiver-{row['k']}-{row['width']}x{row['height']}" / "content" / (row["key"] + ".vup")
            if (receipt["output_sha256"] != digest or receipt["source_id"] != row["key"]
                    or receipt["style_id"] != row["style"]
                    or receipt["content_sha256"] != hashlib.sha256(adapter.read_bytes()).hexdigest()):
                raise ValueError(f"Receiver receipt disagrees with image or content adapter: {image}")
            row["image_sha256"] = digest
        elif not args.prepare_only:
            raise FileNotFoundError(image)
        combined[row["source"], row["tag"], row["style"]] = row
    temporary = inventory.with_suffix(".tmp")
    temporary.write_text(json.dumps(list(combined.values()), indent=2))
    temporary.replace(inventory)
    print(f"verified {len(rows)} installed streams; {len(combined)} total rows", flush=True)


if __name__ == "__main__":
    main()
