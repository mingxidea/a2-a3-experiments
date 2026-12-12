"""Review receipt-verified V2 downloads using paired Kodak cells."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

try:
    from cv2 import sepFilter2D
except ImportError:
    sepFilter2D = None


BASES = ("S0_baseline", "Early_content_only")
METRICS = ("psnr_db", "ssim", "ms_ssim", "ms_ssim_rgb", "dists", "lpips_cpu",
           "dino_mix", "clip_i_cpu", "nr_r03_target_style_score", "csd_top1",
           "official_topiq_nr_cpu", "liqe_cpu")
GUARDS = dict(nr_r03_target_style_score=-.02, csd_top1=-.03, official_topiq_nr_cpu=-.02, liqe_cpu=-.15)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        doc = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        doc.writeheader()
        doc.writerows(rows)


def read_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"), dtype=np.float64)


def pixels(ref, result):
    a, b = read_rgb(ref), read_rgb(result)
    if a.shape != b.shape or a.shape[0] * a.shape[1] != 393216:
        raise ValueError(f"Expected matching native Kodak shapes: {result}")
    mse = np.square(a - b).mean()
    x = np.arange(-5, 6)
    weights = np.exp(-.5 * (x / 1.5) ** 2)
    weights /= weights.sum()

    def blur(v):
        if sepFilter2D is not None:
            return sepFilter2D(v, -1, weights, weights)[5:-5, 5:-5]
        for axis in (0, 1):
            windows = np.lib.stride_tricks.sliding_window_view(v, 11, axis=axis)
            v = sum(w * windows[..., i] for i, w in enumerate(weights))
        return v

    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a*a) - ma*ma, blur(b*b) - mb*mb, blur(a*b) - ma*mb
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return dict(psnr_db=10 * math.log10(255**2 / mse) if mse else math.inf,
                ssim=float(np.mean(((2*ma*mb+c1)*(2*cov+c2)) / ((ma*ma+mb*mb+c1)*(va+vb+c2)))))


def key(row):
    return tuple(row[name] for name in ("source", "tag", "style"))


def collect(root, reference, pins, wire):
    records, pending = [], []
    for receipt in sorted(root.glob("*/*/*/*.json")):
        folder = receipt.parent
        image = receipt.with_suffix(".png")
        if not image.exists():
            continue
        try:
            row = json.loads(receipt.read_bytes())
        except (OSError, ValueError):
            pending.append(str(receipt))
            continue
        source, tag, style = key(row)
        scheme = row["scheme"]
        if (folder.name != f"{source}-{tag}" or style != image.stem or
                folder.parent.name != scheme or sha(image) != row["output_sha256"]):
            raise ValueError(f"Render receipt/hash mismatch: {receipt}")
        ref = reference / f"{source}.png"
        if sha(ref) != pins[source]:
            raise ValueError(f"Reference SHA-256 differs: {ref}")
        if scheme.startswith("A3R5"):
            baseline_wire = wire[source, tag, style]
            if any(str(row[k]) != str(baseline_wire[k]) for k in ("stream_sha256", "installed_bytes")):
                raise ValueError(f"Rendered hybrid packet differs from local verified packet: {receipt}")
        installed = int(row["installed_bytes"])
        if float(row["installed_bpp"]) != installed * 8 / 393216:
            raise ValueError(f"Wire byte accounting mismatch: {receipt}")
        records.append(dict(id=f"{scheme}/{source}/{tag}/{style}", scheme=scheme, source=source,
                            tag=tag, style=style, image=str(image.resolve()), image_sha256=row["output_sha256"],
                            reference=str(ref.resolve()), reference_sha256=pins[source], installed_bytes=installed,
                            installed_bpp=installed * 8 / 393216, **pixels(ref, image)))
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Duplicate candidate records")
    return records, pending


def summaries(new, archived):
    reports = []
    for scheme in sorted({r["scheme"] for r in new}):
        subset = {key(row): row for row in new if row["scheme"] == scheme}
        for base, table in archived.items():
            for metric in METRICS:
                by_source = defaultdict(list)
                for item, row in subset.items():
                    old = table.get(item)
                    if old is None or not row.get(metric) or not old.get(metric):
                        continue
                    if row["reference_sha256"] != old["reference_sha256"]:
                        raise ValueError(f"Reference mismatch in pair {item}")
                    a, b = float(row[metric]), float(old[metric])
                    if not math.isfinite(a) or not math.isfinite(b):
                        continue
                    by_source[item[0]].append(a - b)
                if not by_source:
                    continue
                source_means = np.array([fmean(v) for _, v in sorted(by_source.items())])
                count = len(source_means)
                interval = [None, None]
                if count >= 2:
                    rng = np.random.default_rng(20261210)
                    boot = rng.choice(source_means, (10000, count), replace=True).mean(1)
                    interval = np.quantile(boot, [.025, .975]).tolist()
                mean = float(source_means.mean())
                reports.append(dict(scheme=scheme, baseline=base, metric=metric, pairs=sum(map(len, by_source.values())),
                                    sources=count, mean_paired_delta=mean, ci95_low=interval[0], ci95_high=interval[1],
                                    guardrail_threshold=GUARDS.get(metric, ""),
                                    partial_guardrail_pass=mean >= GUARDS[metric] if metric in GUARDS else ""))
    return reports


def rate_changes(new, archived):
    rates = ("R015", "R055", "R120", "R220")
    direction = dict(psnr_db=1, ssim=1, ms_ssim=1, ms_ssim_rgb=1, dists=-1, lpips_cpu=-1, dino_mix=1)
    rows = []
    for scheme in sorted({row["scheme"] for row in new}):
        table = {key(r): r for r in new if r["scheme"] == scheme}
        sets = sorted({(source, style) for source, _, style in table})
        for base, historical in archived.items():
            for first, second in (*zip(rates, rates[1:]), (rates[0], rates[-1])):
                changes = defaultdict(list)
                for source, style in sets:
                    low, high = (source, first, style), (source, second, style)
                    if not all(k in t for t in (table, historical) for k in (low, high)):
                        continue
                    for metric, sign in direction.items():
                        values = [t[k].get(metric) for t in (table, historical) for k in (low, high)]
                        if not all(x is not None and x != "" and math.isfinite(float(x)) for x in values):
                            continue
                        a, b, c, d = map(float, values)
                        gap = float(table[high]["installed_bpp"]) - float(table[low]["installed_bpp"])
                        if gap <= 0:
                            raise ValueError(f"Non-increasing installed bitrate: {scheme}/{source}/{style}")
                        changes[metric].append((sign * (b-a), sign * (d-c), sign * (b-a) * .01 / gap))
                for metric, pairs in changes.items():
                    rows.append(dict(scheme=scheme, baseline=base, metric=metric, from_rate=first, to_rate=second,
                                     pairs=len(pairs), favorable_candidate_gain=fmean(x[0] for x in pairs),
                                     favorable_baseline_gain=fmean(x[1] for x in pairs),
                                     paired_candidate_win_rate=fmean(x[0] > 0 for x in pairs),
                                     paired_baseline_win_rate=fmean(x[1] > 0 for x in pairs),
                                     candidate_gain_per_0_01_bpp=fmean(x[2] for x in pairs)))
    return rows


def paired_rows(new, archived):
    rows = []
    for item in new:
        for label, table in archived.items():
            base = table.get(key(item))
            if base is None:
                continue
            joined = dict(scheme=item["scheme"], baseline=label, source=item["source"], tag=item["tag"],
                          style=item["style"], reference_sha256=item["reference_sha256"],
                          candidate_image_sha256=item["image_sha256"], baseline_image_sha256=base["image_sha256"],
                          candidate_bpp=item["installed_bpp"], baseline_bpp=base["installed_bpp"])
            for name in METRICS:
                if name in item and base.get(name):
                    joined[f"candidate_{name}"] = item[name]
                    joined[f"baseline_{name}"] = base[name]
                    joined[f"delta_{name}"] = float(item[name]) - float(base[name])
            rows.append(joined)
    return rows


def visual(out, new, archived, baseline_roots, ref, best):
    cols = ("Source", *BASES, best, "A3R5_sigma090", "A3R5_sigma085")
    seen = {(r["scheme"], *key(r)): Path(r["image"]) for r in new}
    styles = ("Oil_Painting", "Vector", "Origami", "Rick_Morty")
    rows = [(s, t, st) for s in ("kodim03", "kodim23") for t in ("R015", "R220") for st in styles]
    canvas = Image.new("RGB", (140 + 220 * len(cols), 35 + 151 * len(rows)), "#f4f5f7")
    draw = ImageDraw.Draw(canvas)
    for j, scheme in enumerate(cols):
        draw.text((145 + j * 220, 10), scheme, fill="#172238")
    for i, (source, tag, style) in enumerate(rows):
        y = 35 + i * 151
        draw.multiline_text((8, y + 15), f"{source}\n{tag}\n{style}", fill="#172238")
        for j, scheme in enumerate(cols):
            x = 140 + j * 220
            if scheme == "Source":
                path = ref / f"{source}.png"
            elif scheme in BASES:
                candidates = [base / scheme / f"{source}-{tag}" / f"{style}.png" for base in baseline_roots]
                path = next((p for p in candidates if p.is_file()), candidates[0])
                pin = archived[scheme].get((source, tag, style))
                if path.is_file() and (pin is None or sha(path) != pin["image_sha256"]):
                    raise ValueError(f"Archived comparison image SHA-256 differs: {path}")
            else:
                path = seen.get((scheme, source, tag, style))
            if path is None or not path.is_file():
                draw.text((x + 8, y + 48), "Pending", fill="#5b6579")
                continue
            with Image.open(path) as image:
                image.thumbnail((214, 142), Image.Resampling.LANCZOS)
                canvas.paste(image.convert("RGB"), (x, y))
    canvas.save(out / "fig_fr_v2_visual_compare_kodim03_kodim23.jpg", quality=87, optimize=True)


def merge_cloud_scores(cloud, rows):
    index = {(r["scheme"], *key(r)): r for r in rows}
    for scores in sorted((cloud / "scores").glob("*/scores.csv")):
        receipt = scores.with_suffix(".receipt.json")
        if not receipt.is_file():
            continue
        evidence = json.loads(receipt.read_bytes())
        if evidence.get("scores_sha256") != sha(scores):
            raise ValueError(f"Frozen cloud score SHA-256 differs: {scores}")
        for score in load(scores):
            candidate = index.get((scores.parent.name, *key(score)))
            if candidate is None:
                continue
            if any(candidate[k] != score[k] for k in ("reference_sha256", "image_sha256")):
                raise ValueError(f"Frozen cloud score refers to different bytes: {candidate['id']}")
            candidate.update({m: score[m] for m in METRICS if score.get(m) and m not in candidate})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cloud", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--style-cpu-limit", type=int, default=0, help="Score up to N new verified images per scheme with the frozen local backends")
    p.add_argument("--clip-csd-only", action="store_true", help="Use the frozen CPU CSD and CLIP-I component without the other model workers")
    p.add_argument("--best", default="E3_style_preserving_boost", help="Select the visual E column after gate ranking")
    a = p.parse_args()
    repo = a.repo.resolve()
    work = repo / "work/weekly-1210-fr"
    ref = repo / "experiments/kodak_style_routes/full24/input/sources"
    score_paths = {"S0_baseline": work / "upstream/stage1_pilot/S0_baseline/scores.csv",
                   "Early_content_only": work / "scores/Early_content_only/scores.csv"}
    archived = {n: {key(r): r for r in load(path)} for n, path in score_paths.items()}
    pins = {}
    for table in archived.values():
        for (source, _, _), row in table.items():
            if pins.setdefault(source, row["reference_sha256"]) != row["reference_sha256"]:
                raise ValueError(f"Conflicting archived reference hashes: {source}")
    wire = {key(r): r for r in json.loads(Path(__file__).with_name("a3r5-wire-audit.json").read_text())}
    a.out.mkdir(parents=True, exist_ok=True)
    rows, pending = collect(a.cloud, ref, pins, wire)
    write(a.out / "pixel-scores.csv", rows)
    if a.style_cpu_limit > 0:
        driver = repo / "results/A7/ultralow-efficiency/score_local_backends.py"
        fields = "id source tag style image image_sha256 reference reference_sha256".split()
        for scheme in sorted({r["scheme"] for r in rows}):
            candidates = [r for r in rows if r["scheme"] == scheme][:a.style_cpu_limit]
            dest = a.out / "frozen-cpu" / scheme
            dest.mkdir(parents=True, exist_ok=True)
            inventory = dest / "inputs.csv"
            result = dest / "scores.csv"
            write(inventory, [{k:r[k] for k in fields} for r in candidates])
            if a.clip_csd_only:
                sys.path.insert(0, str(driver.parent))
                import score_local_backends as backend

                for relative, digest in backend.FROZEN.values():
                    backend.checked(repo / relative, digest)
                digest = sha(inventory)
                result = dest / f"clip-csd-{digest[:12]}.csv"
                receipt_file = result.with_suffix(".provenance.json")
                if not receipt_file.is_file():
                    argv = [sys.executable, "-B", "-X", "faulthandler", str(driver), "--component", "clip", "--input", str(inventory),
                            "--asset-root", str(repo), "--output", str(result), "--device", "cpu"]
                    execution = backend.command(argv, backend.environment("cpu"), result.with_suffix(".log"),
                                                "clip", result.with_suffix(".cache.json"))
                    receipt = json.loads(result.with_suffix(".receipt.json").read_text())
                    receipt_file.write_text(json.dumps(dict(inputs_sha256=digest, points_sha256=sha(result),
                                                            execution=execution, frozen_runtime=receipt), indent=2),
                                            encoding="utf-8")
            else:
                receipt_file = dest / "official_nr_receipt.json"
            evidence = json.loads(receipt_file.read_text()) if receipt_file.is_file() else {}
            if not a.clip_csd_only and not (result.is_file() and evidence.get("inputs_sha256") == sha(inventory)
                    and evidence.get("points_sha256") == sha(result)):
                subprocess.run([sys.executable, "-B", str(driver), "--input", str(inventory), "--asset-root", str(repo),
                                "--output", str(result), "--device", "cpu"], check=True)
            evidence = json.loads(receipt_file.read_text())
            if evidence.get("inputs_sha256") != sha(inventory) or evidence.get("points_sha256") != sha(result):
                raise ValueError(f"Frozen CPU score receipt differs: {scheme}")
            scored = {r["id"]:r for r in load(result)}
            for row in candidates:
                row.update({m: scored[row["id"]][m] for m in METRICS if m in scored[row["id"]] and m not in row})
                if a.clip_csd_only:
                    row["csd_top1"] = int(float(scored[row["id"]]["target_rank_cpu"]) == 1)
                    row["csd_target_rank"] = scored[row["id"]]["target_rank_cpu"]
    merge_cloud_scores(a.cloud, rows)
    write(a.out / "verified-candidate-scores.csv", rows)
    write(a.out / "paired-per-image.csv", paired_rows(rows, archived))
    write(a.out / "paired-bootstrap.csv", summaries(rows, archived))
    write(a.out / "paired-rate-changes.csv", rate_changes(rows, archived))
    if rows:
        visual(a.out, rows, archived, (work / "download", a.cloud / "dev", a.cloud / "baselines"), ref, a.best)
    print(json.dumps(dict(verified_rendered_images=len(rows), unreadable_receipts=pending, cpu_style_limit=a.style_cpu_limit)))


if __name__ == "__main__":
    main()






