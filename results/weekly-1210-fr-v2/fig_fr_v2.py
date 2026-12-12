"""Produce six-column review and matched physical-rate curves for complete V2 development arms."""
import argparse
import json
from itertools import product
from pathlib import Path
from statistics import fmean

from PIL import Image, ImageDraw

from review_v2 import GUARDS, key, load, sha, write
from route_a_render import DEV_RATES, DEV_SOURCES, SCHEDULES


STYLES = ("Oil_Painting", "Vector", "Origami", "Rick_Morty")
E_ARMS = tuple(name for name in SCHEDULES if name.startswith("E"))
H_ARMS = ("A3R5_sigma090", "A3R5_sigma085")
BASES = ("S0_baseline", "Early_content_only")
WIRE_RATES = DEV_RATES[1:]
ENDPOINTS = ("R015", "R220")


def load_panel(path, rates):
    rows = load(path)
    table = {key(r): r for r in rows}
    if len(rows) != len(table) or table.keys() != set(product(DEV_SOURCES, rates, STYLES)):
        raise ValueError(f"Expected complete development roster: {path}")
    return table


def mean(table, metric, rate=None):
    return fmean(float(r[metric]) for r in table.values() if r["tag"] == rate or rate is None)


def improvement(table):
    return tuple(direction * (mean(table, metric, "R220") - mean(table, metric, "R015"))
                 for metric, direction in (("psnr_db", 1), ("dino_mix", 1), ("lpips_cpu", -1)))


def choose(tables, gate):
    early, s0 = (tables[n] for n in (BASES[1], BASES[0]))
    differences = {n: tuple(a-b for a,b in zip(improvement(tables[n]), improvement(early))) for n in E_ARMS}
    qualified = [n for n in E_ARMS if min(differences[n]) > 0 and all(
        mean(tables[n], m) - mean(s0, m) >= limit for m, limit in GUARDS.items())]
    winner = min(qualified, key=lambda n: (*[-x for x in differences[n]], n)) if qualified else None
    if gate and json.loads(gate.read_bytes()).get("winner") != winner:
        raise ValueError("Supplied gate disagrees with the complete frozen E-panel scores")
    endpoints = {n: fmean(mean(tables[n], "psnr_db", t) for t in ENDPOINTS) for n in E_ARMS}
    visual = winner or min(E_ARMS, key=lambda n: (-endpoints[n], n))
    return visual, winner, endpoints


def paths_for(a, work, refs, tables, visual, pins):
    cells = tuple(product(("kodim03", "kodim23"), ENDPOINTS, STYLES))
    cells_paths, audit, missing = {}, [], []
    for source, tag, style in cells:
        ref = refs / f"{source}.png"
        if sha(ref) != pins[source]:
            raise ValueError(f"Original SHA-256 mismatch: {ref}")
        cells_paths[source, tag, style] = [ref]
        for scheme in (*BASES, visual, *H_ARMS):
            if scheme == BASES[0]:
                roots = (work / "download/native-control/historical", a.cloud / "baselines/S0_baseline")
            elif scheme == BASES[1]:
                roots = (work / "download/Early_content_only", a.cloud / "baselines/Early_content_only")
            else:
                roots = (a.cloud / ("hybrid" if scheme in H_ARMS else "dev") / scheme,)
            candidates = [root / f"{source}-{tag}" / f"{style}.png" for root in roots]
            path = next((p for p in candidates if p.is_file()), None)
            row = tables[scheme][source, tag, style]
            if path is None:
                missing.append(dict(source=source, tag=tag, style=style, scheme=scheme,
                                    image_sha256=row["image_sha256"], expected_local_path=str(candidates[0]),
                                    recorded_render_path=row.get("image", "")))
                continue
            if sha(path) != row["image_sha256"]:
                raise ValueError(f"Image differs from frozen scoring SHA-256: {path}")
            cells_paths[source, tag, style].append(path)
            audit.append(dict(source=source, tag=tag, style=style, scheme=scheme,
                              reference_sha256=pins[source], image_sha256=row["image_sha256"]))
    return cells_paths, audit, missing


def collage(path, cells, visual, winner):
    columns = ("Source", "S0", "Early", visual.split("_")[0] + (" (winner)" if winner else " (not selected)"),
               "A3R5 sigma 0.90", "A3R5 sigma 0.85")
    canvas = Image.new("RGB", (144 + 216*6, 33 + 150*len(cells)), "#f4f5f7")
    draw = ImageDraw.Draw(canvas)
    for j, label in enumerate(columns):
        draw.text((146 + j*216, 10), label, fill="#172238")
    for i, (cell, images) in enumerate(cells.items()):
        y = 33+i*150
        draw.multiline_text((8, y+10), "\n".join(cell), fill="#172238")
        for j, image in enumerate(images):
            with Image.open(image) as picture:
                picture.thumbnail((212, 144), Image.Resampling.LANCZOS)
                canvas.paste(picture.convert("RGB"), (144+j*216, y))
    canvas.save(path, optimize=True, quality=87)
    if path.stat().st_size >= 3_000_000:
        raise ValueError("Visual sheet exceeded size cap")


def rd(out, tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = ("#4f6583", "#879258", "#7a5d97", "#864b74", "#3b7550", "#a6542d", "#1e7b82",
            "#735341", "#425b95")
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8), constrained_layout=True)
    for axis, (metric, label) in zip(axes, (("psnr_db", "RGB PSNR (dB)"), ("dino_mix", "DINO mix"),
                                           ("lpips_cpu", "LPIPS"))):
        for (name, table), color in zip(tables.items(), cols):
            x = [mean(table, "installed_bpp", t) for t in WIRE_RATES]
            y = [mean(table, metric, t) for t in WIRE_RATES]
            arm = name.split("_")[0] if name in E_ARMS else name
            arm = {"S0_baseline": "S0", "Early_content_only": "Early",
                   H_ARMS[0]: "A3R5 σ=0.90", H_ARMS[1]: "A3R5 σ=0.85",
                   "T2__Early_content_only": "T2 + Early", "T2__E3_style_preserving": "T2 + E3"}.get(name, arm)
            axis.plot(x, y, marker="o", markersize=4, linewidth=1.35, color=color, label=arm)
        axis.set(xlabel="Installed bpp", ylabel=label)
        axis.grid(axis="y", color="#dce4ed", linewidth=.6)
        axis.spines[["top", "right"]].set_visible(False)
    axes[1].legend(fontsize=7, frameon=False, ncol=2)
    fig.suptitle("Kodak development panel  ·  12 matched images per rate")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_fr_v2_rd_comparison.{ext}", dpi=210)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cloud", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--gate", type=Path)
    a = p.parse_args()
    repo = Path(__file__).resolve().parents[2]
    work = repo / "work/weekly-1210-fr"
    refs = repo / "experiments/kodak_style_routes/full24/input/sources"
    paths = {BASES[0]: work / "upstream/stage1_pilot/S0_baseline/scores.csv",
             BASES[1]: work / "scores/Early_content_only/scores.csv"}
    optional = [n for n in SCHEDULES if n.startswith("T2__") and all(
        (a.cloud / "scores" / n / file).is_file() for file in ("scores.csv", "scores.receipt.json"))]
    for scheme in (*E_ARMS, *H_ARMS, *optional):
        score = a.cloud / "scores" / scheme / "scores.csv"
        receipt = json.loads(score.with_suffix(".receipt.json").read_bytes())
        if sha(score) != receipt["scores_sha256"]:
            raise ValueError(f"Frozen score receipt mismatch: {score}")
        paths[scheme] = score
    tables = {n: load_panel(path, WIRE_RATES if n in H_ARMS else DEV_RATES) for n,path in paths.items()}
    pins = {}
    for table in tables.values():
        for (source, _, _), row in table.items():
            if pins.setdefault(source, row["reference_sha256"]) != row["reference_sha256"]:
                raise ValueError(f"Different reference SHA-256 for {source}")
    a.out.mkdir(parents=True, exist_ok=True)
    visual, winner, endpoints = choose(tables, a.gate)
    rd(a.out, tables)
    cells, audit, missing = paths_for(a, work, refs, tables, visual, pins)
    if missing:
        write(a.out / "fig_fr_v2_missing_assets.csv", missing)
        raise SystemExit(f"Rate curves completed; {len(missing)} missing PNGs listed in fig_fr_v2_missing_assets.csv")
    (a.out / "fig_fr_v2_missing_assets.csv").unlink(missing_ok=True)
    collage(a.out / "fig_fr_v2_visual_compare_kodim03_kodim23.jpg", cells, visual, winner)
    write(a.out / "fig_fr_v2_visual_verification.csv", audit)
    (a.out / "fig_fr_v2_receipt.json").write_text(json.dumps(dict(winner=winner, visual_e=visual,
        endpoint_average_psnr=endpoints, score_sha256={n: sha(p) for n,p in paths.items()},
        figures_sha256={n:sha(a.out / n) for n in ("fig_fr_v2_rd_comparison.png", "fig_fr_v2_rd_comparison.pdf",
                                                   "fig_fr_v2_visual_compare_kodim03_kodim23.jpg")}), indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()

