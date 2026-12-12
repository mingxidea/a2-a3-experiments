"""Score one-, eight-, and historical thirty-step Oil Painting images."""
import argparse
from itertools import product
import json
from pathlib import Path
from statistics import fmean

from PIL import Image, ImageDraw, ImageOps

from analyze_native import SOURCES, RATES, METRICS, digest, measure, rate_metadata, require, write_csv

STEPS = (30, 1, 8)
STYLE = "Oil_Painting"
MATCH_FIELDS = (
    "width", "height", "seed", "source_id", "style_id", "arm", "caption",
    "positive_prompt", "negative_prompt", "content_gain", "style_gain", "content_profile",
    "style_profile", "layers", "content_sha256", "style_sha256", "sigma", "cfg",
    "native_cfg", "anchor_sha256", "sampler", "merge",
)


def input_paths(root, key, steps):
    folder = root / "historical" if steps == 30 else root / "step-count" / f"s{steps}"
    image = folder / key / f"{STYLE}.png"
    return image, image.with_suffix(".json")


def endpoint_sheet(data, output, points):
    rates = (RATES[0], RATES[-1])
    thumb = (210, 144)
    margin, header, row_height = 12, 32, 186
    canvas = Image.new("RGB", (margin * 2 + 7 * 226, header + 4 * row_height), "white")
    draw = ImageDraw.Draw(canvas)
    columns = [(0, None), *((steps, rate) for steps in (1, 8, 30) for rate in rates)]
    for col, (steps, rate) in enumerate(columns):
        label = "Source" if rate is None else f"{steps} {'step' if steps == 1 else 'steps'} / {rate}"
        draw.text((margin + col * 226, 9), label, fill="#18232e")
    for row, source in enumerate(SOURCES):
        for col, (steps, rate) in enumerate(columns):
            x, y = margin + col * 226, header + row * row_height
            if rate is None:
                path = data / "references" / f"{source}.png"
                caption = source
            else:
                path = input_paths(data, f"{source}-{rate}", steps)[0]
                metrics = points[source, rate, steps]
                caption = f"{metrics['psnr_db']:.2f} dB / SSIM {metrics['ssim']:.3f}"
            with Image.open(path) as original:
                image = ImageOps.contain(original.convert("RGB"), thumb)
                canvas.paste(image, (x + (thumb[0] - image.width) // 2, y))
            draw.text((x, y + thumb[1] + 5), caption, fill="#18232e")
    canvas.save(output / "endpoint-comparison.png")

def run(data, output):
    prepared = data / "prepared.json"
    by_key = {}
    for row in json.loads(prepared.read_bytes()):
        if row["style"] == STYLE and row["source"] in SOURCES and row["tag"] in RATES:
            key = (row["source"], row["tag"])
            require(key not in by_key, f"Duplicate packet manifest record: {key}")
            by_key[key] = row
    required = [path for source, rate, steps in product(SOURCES, RATES, STEPS)
                for path in input_paths(data, f"{source}-{rate}", steps)]
    missing = [path for path in required if not path.is_file()]
    require(not missing, f"Missing {len(missing)} image/receipt files; first: {next(iter(missing), None)}")
    grid_path = data / "step-count" / "s1" / "grid.json"
    grid = json.loads(grid_path.read_bytes())
    require(grid["sigmas"] == [1.0, 0.0] and grid["original_shift_terminal"] == 0.02
            and grid["actual_shift_terminal"] is None, "Unexpected corrected single-step scheduler grid")
    wrapper = Path(__file__).with_name("short_step.py")
    require(grid["wrapper_sha256"] == digest(wrapper), "Single-step wrapper hash mismatch")
    failure = data / "one-step-original.log"
    text = failure.read_text(encoding="utf-8")
    require("invalid value encountered in divide" in text and "Nonfinite composed latent" in text,
            "Missing original one-step failure evidence")
    points = []
    for source, rate in product(SOURCES, RATES):
        key = f"{source}-{rate}"
        packet = by_key[source, rate]
        reference = data / "references" / f"{source}.png"
        require(digest(reference) == packet["reference_sha256"], f"Reference digest mismatch: {source}")
        installed_bytes, bpp, first_bpp = rate_metadata(packet)
        historical = json.loads(input_paths(data, key, 30)[1].read_bytes())
        require(historical["source_id"] == key and historical["style_id"] == STYLE
                and historical["arm"] == "both", f"Archive identity mismatch: {key}")
        for name in ("seed", "caption", "width", "height", "cfg", "content_gain", "style_gain", "style_sha256"):
            require(historical[name] == packet[name], f"Manifest/receipt mismatch: {key} {name}")
        binary = data / packet["stream"]
        expected = packet["stream_sha256"]
        available = binary.is_file()
        if available:
            require(digest(binary) == expected and binary.stat().st_size == installed_bytes,
                    f"Installed packet bytes/digest mismatch: {key}")
        first_binary = data / packet["first_use_stream"]
        first_available = first_binary.is_file()
        first_expected = packet["first_use_stream_sha256"]
        if first_available:
            require(digest(first_binary) == first_expected and first_binary.stat().st_size == int(packet["first_use_bytes"]),
                    f"First-use packet bytes/digest mismatch: {key}")
        for steps in STEPS:
            path, receipt_path = input_paths(data, key, steps)
            receipt = json.loads(receipt_path.read_bytes())
            image_hash = digest(path)
            require(image_hash == receipt["output_sha256"], f"Image digest mismatch: {path}")
            require(receipt["denoise_steps"] == steps, f"Wrong step count: {path}")
            for field in MATCH_FIELDS:
                require(receipt[field] == historical[field], f"Mismatch against historical: {path} {field}")
            require(receipt["runtime"]["shared_model"] == historical["runtime"]["shared_model"],
                    f"Shared model mismatch: {path}")
            reported_packet = receipt.get("stream_sha256") or receipt.get("packet_sha256")
            if reported_packet:
                require(reported_packet == expected, f"Receipt/manifest stream digest mismatch: {path}")
            metrics = measure(path, reference)
            require([metrics["width"], metrics["height"]] == receipt["output_size"] ==
                    [packet["width"], packet["height"]], f"Image size mismatch: {path}")
            points.append(dict(source=source, tag=rate, steps=steps, installed_bpp=bpp, installed_bytes=installed_bytes,
                               first_use_bpp=first_bpp, **metrics, installed_stream_sha256=expected,
                               installed_stream_bytes_verified=available, receipt_has_stream_sha256=bool(reported_packet),
                               first_use_stream_sha256=first_expected, first_use_stream_bytes_verified=first_available,
                               decoded_content_sha256=receipt["content_sha256"], decoded_style_sha256=receipt["style_sha256"],
                               image_sha256=image_hash, receipt_sha256=digest(receipt_path),
                               reference_sha256=packet["reference_sha256"], code_sha256=receipt["code_sha256"],
                               runtime_module_sha256=receipt["runtime"]["module_sha256"],
                               gpu=receipt["runtime"]["gpu"], torch=receipt["runtime"]["torch"],
                               cuda=receipt["runtime"]["cuda"]))
    indexed = {(r["source"], r["tag"], r["steps"]): r for r in points}
    paired = []
    for source, rate, steps in product(SOURCES, RATES, STEPS[1:]):
        current, historical = (indexed[source, rate, n] for n in (steps, 30))
        paired.append(dict(source=source, tag=rate, steps=steps, installed_bpp=current["installed_bpp"],
                             **{f"delta_{metric}_vs_30": current[metric] - historical[metric] for metric in METRICS}))
    endpoints = []
    summaries = []
    for metric, steps in product(METRICS, STEPS):
        gains = []
        for source in SOURCES:
            curve = [indexed[source, rate, steps] for rate in RATES]
            adj = [right[metric] - left[metric] for left, right in zip(curve, curve[1:])]
            end_gain = curve[-1][metric] - curve[0][metric]
            gains.append(end_gain)
            hist_gain = indexed[source, RATES[-1], 30][metric] - indexed[source, RATES[0], 30][metric]
            span = curve[-1]["installed_bpp"] - curve[0]["installed_bpp"]
            require(all(right["installed_bpp"] > left["installed_bpp"] for left, right in zip(curve, curve[1:])),
                    f"Non-increasing rate schedule: {source}")
            endpoints.append(dict(source=source, metric=metric, steps=steps, R015=curve[0][metric],
                                  R220=curve[-1][metric], R015_bpp=curve[0]["installed_bpp"],
                                  R220_bpp=curve[-1]["installed_bpp"], endpoint_gain=end_gain,
                                  endpoint_gain_per_0_1_bpp=.1 * end_gain / span, gain_change_vs_30=end_gain - hist_gain,
                                  positive_adjacent_steps=sum(x > 0 for x in adj), nondecreasing=all(x >= 0 for x in adj)))
        summaries.append(dict(metric=metric, steps=steps, mean_endpoint_gain=fmean(gains),
                              positive_endpoint_sources=sum(x > 0 for x in gains),
                              mean_metric=fmean(r[metric] for r in points if r["steps"] == steps),
                              mean_same_packet_delta_vs_30=fmean(
                                  indexed[s, r, steps][metric] - indexed[s, r, 30][metric]
                                  for s, r in product(SOURCES, RATES))))
    output.mkdir(parents=True, exist_ok=True)
    endpoint_sheet(data, output, indexed)
    for name, rows in (("metrics", points), ("paired_deltas", paired),
                       ("source_endpoints", endpoints), ("summary", summaries)):
        write_csv(output / f"{name}.csv", rows)
    (output / "receipt.json").write_text(json.dumps({
        "prepared_sha256": digest(prepared), "points": len(points), "pairs": len(paired),
        "one_step_grid_sha256": digest(grid_path), "one_step_grid": grid,
        "original_one_step_failure_sha256": digest(failure),
        "endpoint_rows": len(endpoints), "steps": STEPS,
        "packet_bytes_verified": sum(r["installed_stream_bytes_verified"] for r in points),
        "first_use_packet_bytes_verified": sum(r["first_use_stream_bytes_verified"] for r in points),
        "stream_hash_recorded_by_renderer": sum(r["receipt_has_stream_sha256"] for r in points),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)





