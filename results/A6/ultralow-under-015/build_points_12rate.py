"""Assemble the 12-rate per-image points table from the archived A3R3 grid and the A6 grid.

The archived eight-rate table (``results/A4/kodak-final/evaluation/kodak24_8rate_full_metrics_r03.csv``)
already carries every decoupled metric column the aggregation layer needs.  The four A6 tags come
from ``a3_ultralow_points.csv``.  This script projects both sources onto one schema so that
``aggregate_a6.py`` can build the 12-rate summary, the paired contrasts and the frontier tables,
and it also emits the archived-only subset so the published A5 self-check can still be re-run.
"""
import argparse
import csv
import sys
from pathlib import Path

STYLES = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting",
          "3D_Chibi", "Rick_Morty", "Ghibli")
TAGS_8 = ("R015", "R020", "R035", "R055", "R080", "R120", "R160", "R220")
TAGS_4 = ("R_text", "R005", "R0075", "R010")
COLUMNS = ("id", "source", "style", "tag", "installed_bpp", "first_use_bpp",
           "dino_cls", "dino_patch4x4_mean", "dino_patch_p20", "dino_mix",
           "lpips_cpu", "official_topiq_nr_cpu", "liqe_cpu", "clip_i_cpu", "csd_cpu",
           "target_rank_cpu", "csd_top1", "csd_mean_rank",
           "nr_r03_target_style_score", "nr_r03_selectivity") + tuple(
    "nr_r03_prediction_" + style for style in STYLES)


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    return path


def project(rows, source_name):
    projected = []
    for row in rows:
        out = {key: row.get(key, "") for key in COLUMNS}
        out["id"] = row.get("id") or f"{row['source']}-{row['tag']}-{row['style']}"
        for style in STYLES:
            key = "nr_r03_prediction_" + style
            if str(out.get(key, "")).strip() == "":
                out[key] = row.get("nr_r03_" + style, "")
        if str(out.get("nr_r03_target_style_score", "")).strip() == "":
            matched = row.get("nr_r03_prediction_" + row["style"])
            if matched is None:
                matched = row.get("nr_r03_" + row["style"])
            if matched is None:
                raise SystemExit(f"{source_name}: no target-style R03 score for {out['id']}")
            out["nr_r03_target_style_score"] = matched
        for key in ("installed_bpp", "first_use_bpp", "dino_cls", "dino_patch4x4_mean",
                    "dino_patch_p20", "dino_mix", "lpips_cpu", "official_topiq_nr_cpu",
                    "liqe_cpu", "clip_i_cpu", "csd_cpu", "target_rank_cpu",
                    "nr_r03_target_style_score"):
            if str(out.get(key, "")).strip() == "":
                raise SystemExit(f"{source_name}: missing {key} for {out['id']}")
            float(out[key])
        projected.append(out)
    return projected


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--a6", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archived-only", type=Path, default=None)
    parser.add_argument("--expect-a6", type=int, default=0,
                        help="enforce an exact A6 row count (960 for the full grid)")
    args = parser.parse_args()

    archived = project(read(args.archive), "archive")
    if len(archived) != 1920:
        raise SystemExit(f"archived grid has {len(archived)} rows, expected 1920")
    if {row["tag"] for row in archived} != set(TAGS_8):
        raise SystemExit("archived grid does not carry exactly the eight A3R3 tags")
    new = project(read(args.a6), "a6")
    if args.expect_a6 and len(new) != args.expect_a6:
        raise SystemExit(f"A6 grid has {len(new)} rows, expected {args.expect_a6}")
    unexpected = {row["tag"] for row in new} - set(TAGS_4)
    if unexpected:
        raise SystemExit(f"A6 grid carries unexpected tags: {sorted(unexpected)}")

    keys = [f"{row['source']}|{row['tag']}|{row['style']}" for row in archived + new]
    if len(set(keys)) != len(keys):
        raise SystemExit("duplicate (source, tag, style) between the archived and A6 grids")
    combined = archived + new
    write(args.output, combined)
    if args.archived_only:
        write(args.archived_only, archived)
    tags = {}
    for row in combined:
        tags[row["tag"]] = tags.get(row["tag"], 0) + 1
    print(f"wrote {args.output}: {len(combined)} rows")
    print("tag counts:", {tag: tags[tag] for tag in sorted(tags, key=lambda t: (t != "R_text", t))})
    if args.archived_only:
        print(f"wrote {args.archived_only}: {len(archived)} rows")


if __name__ == "__main__":
    main()
