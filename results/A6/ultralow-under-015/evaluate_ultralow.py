"""A6 decoupled evaluation: content axis, style axis, technical-quality axis.

Three frozen backends are invoked as independent processes and merged by row id.

======================  ====================================================================
backend                 metrics it contributes
======================  ====================================================================
A5 ``predict_decoupled_a5.py``
                        ``dino_cls``, ``dino_patch4x4_mean``, ``dino_patch_p20``, ``dino_mix``
                        (frozen ``DINOv2-Base/14`` spatial), ten ``nr_r03_<style>`` scores plus
                        ``nr_r03_target`` (frozen ``Style-TOPIQ-NR R03``), and with
                        ``--with-official-quality`` the CPU subprocess ``official_topiq_nr_cpu``
                        and ``liqe_cpu`` (independent PIDs, SHA-256 pinned weights)
``lpips_a6.py``         ``lpips_cpu`` (frozen A3 ``lpips`` 0.1 AlexNet worker)
``clip_csd_a6.py``      ``clip_i_cpu``, ``csd_cpu``, ``target_rank_cpu``
======================  ====================================================================

The merged per-image table is the A6 ``a3_ultralow_points.csv``.  Three columns are derived
exactly the way the published A5 ``build_tables.py`` derives them, so the aggregation layer
reproduces the same numbers:

* ``csd_top1``    = 1 when ``target_rank_cpu == 1``
* ``csd_mean_rank`` = ``target_rank_cpu`` as a float
* ``nr_r03_selectivity`` = mean over the nine non-target styles of
  ``(own > other) + 0.5 * (own == other)`` where ``own`` is the target-style prediction

Usage
-----
``python evaluate_ultralow.py --mode points``   score ``WORK/<phase>/rows.json`` (960 images)
``python evaluate_ultralow.py --mode free --input rows.csv --asset-root DIR --output out.csv``
                                                 score an arbitrary image/reference/style list
``python evaluate_ultralow.py --mode merge --a5 ... --lpips ... --clipcsd ...``
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = Path(os.environ.get("A6_WORK", "/root/a6/work"))
PHASE = os.environ.get("A6_PHASE", "ultralow")
A5 = Path(os.environ.get("A5_EVAL_ROOT", "/root/cloud-storage/A5-20261208/results/A5/decoupled-eval"))
A5_CONFIG = A5 / "cloud_paths.json"
EVAL_ENV = os.environ.get("A6_EVAL_PYTHON", "/tmp/a5-nr-env/bin/python")
LPIPS_CLI = Path(os.environ.get("A6_LPIPS_CLI", "/root/a6/lpips/lpips_a6.py"))
LPIPS_HUB = Path(os.environ.get("A6_LPIPS_HUB", "/root/a6/lpips/hub"))
CLIPCSD_CLI = Path(os.environ.get("A6_CLIPCSD_CLI", "/root/a6/clipcsd/clip_csd_a6.py"))
REFERENCE = Path(os.environ.get(
    "A6_REFERENCE_ROOT", "/root/cloud-storage/A3-kodak24-lowrate-20261205/results/reference"))
OUT = WORK / "evaluation"

STYLES = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting",
          "3D_Chibi", "Rick_Morty", "Ghibli")

A5_DINO = ("dino_cls", "dino_patch4x4_mean", "dino_patch_p20", "dino_mix")
OFFICIAL = ("official_topiq_nr_cpu", "liqe_cpu")
NR03 = tuple("nr_r03_" + style for style in STYLES)
POINT_METRICS = A5_DINO + OFFICIAL + ("lpips_cpu", "clip_i_cpu", "csd_cpu", "target_rank_cpu",
                                      "nr_r03_target_style_score") + NR03
DERIVED = ("csd_top1", "csd_mean_rank", "nr_r03_selectivity")


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows, columns=None):
    rows = list(rows)
    if not rows:
        raise ValueError(f"refusing to write an empty table: {path}")
    columns = list(columns or dict.fromkeys(key for row in rows for key in row))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def sha(path):
    import hashlib
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# --------------------------------------------------------------------------- inputs
def rows_to_inputs(rows, asset_root, destination):
    """Project whichever row schema we were given onto id/image/reference/style."""
    projected, seen = [], set()
    for row in rows:
        identifier = row.get("id") or "-".join(
            str(row[key]) for key in ("source", "tag", "style") if row.get(key))
        if not identifier:
            raise ValueError("row without id/source/tag/style")
        if identifier in seen:
            raise ValueError(f"duplicate row id {identifier}")
        seen.add(identifier)
        image = row.get("image")
        reference = row.get("reference") or f"reference/{row['source']}.png"
        if image is None:
            raise ValueError(f"row {identifier} has no image")
        projected.append(dict(id=identifier, image=image, reference=reference,
                              style=row["style"]))
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, projected, ["id", "image", "reference", "style"])
    missing = [row[column] for row in projected for column in ("image", "reference")
               if not (Path(asset_root) / row[column]).is_file()]
    if missing:
        raise ValueError(f"{len(missing)} input files do not resolve under {asset_root}: {missing[:5]}")
    return path, projected


# ------------------------------------------------------------------------- backends
def run_a5(inputs, output, device, batch, official=True, asset_root="/"):
    command = [EVAL_ENV, "-B", str(A5 / "predict_decoupled_a5.py"),
               "--input", str(inputs), "--asset-root", str(asset_root), "--output", str(output),
               "--config", str(A5_CONFIG), "--device", device, "--batch-size", str(batch)]
    if official:
        command.append("--with-official-quality")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="0" if device.startswith("cuda") else "")
    return run_backend(command, cwd=A5, env=env, receipt=output.with_suffix(".receipt.json"))


def run_lpips(inputs, output, device="cpu", asset_root="/"):
    command = [EVAL_ENV, "-B", str(LPIPS_CLI), "--input", str(inputs), "--asset-root", str(asset_root),
               "--output", str(output), "--workspace", str(OUT / "lpips-workspace"),
               "--hub", str(LPIPS_HUB)]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    return run_backend(command, cwd=LPIPS_CLI.parent, env=env)


def run_clipcsd(inputs, output, device="cpu", asset_root="/"):
    command = [EVAL_ENV, "-B", str(CLIPCSD_CLI), "--input", str(inputs), "--asset-root", str(asset_root),
               "--output", str(output), "--device", device]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    return run_backend(command, cwd=CLIPCSD_CLI.parent, env=env)


def run_backend(command, cwd, env, receipt=None):
    print("+", " ".join(str(part) for part in command), flush=True)
    result = subprocess.run([str(part) for part in command], cwd=str(cwd), env=env,
                            capture_output=True)
    if result.returncode:
        sys.stderr.write(result.stdout.decode(errors="replace")[-3000:])
        sys.stderr.write(result.stderr.decode(errors="replace")[-3000:])
        raise RuntimeError(f"backend failed ({result.returncode}): {command[2]}")
    if receipt is not None and not Path(receipt).is_file():
        raise RuntimeError(f"backend did not write its receipt: {receipt}")
    return receipt


# ---------------------------------------------------------------------------- merge
def read_lpips(path, inputs=None):
    """``lpips_a6.py`` writes a JSON payload; fall back to CSV if a table was produced."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if text.lstrip().startswith("{"):
        payload = json.loads(text)
        values = payload["lpips"]
        ids = [row["id"] for row in (inputs if isinstance(inputs, list) else read(inputs))]
        if len(values) != len(ids):
            raise ValueError(f"lpips returned {len(values)} values for {len(ids)} rows")
        return {identifier: dict(lpips=float(value)) for identifier, value in zip(ids, values)}
    return {row["id"]: row for row in read(path)}


def merge(a5_scores, lpips_scores, clipcsd_scores, inputs=None):
    a5 = {row["id"]: row for row in read(a5_scores)}
    lp = read_lpips(lpips_scores, inputs)
    cc = {row["id"]: row for row in read(clipcsd_scores)}
    if not (set(a5) == set(lp) == set(cc)):
        raise ValueError(f"backend row sets differ: {len(a5)} {len(lp)} {len(cc)}")
    merged = []
    for identifier, row in a5.items():
        out = dict(row)
        out["nr_r03_target_style_score"] = float(row["nr_r03_target"])
        out["lpips_cpu"] = float(lp[identifier]["lpips"])
        out["clip_i_cpu"] = float(cc[identifier]["clip_i_cpu"])
        out["csd_cpu"] = float(cc[identifier]["csd_cpu"])
        out["target_rank_cpu"] = int(round(float(cc[identifier]["target_rank_cpu"])))
        for style in STYLES:
            out["nr_r03_prediction_" + style] = float(row["nr_r03_" + style])
        merged.append(out)
    return merged


def derive(rows, strict=False):
    """csd_top1 / csd_mean_rank / nr_r03_selectivity, exactly as build_tables.py.

    ``selectivity`` needs the full ten-style cell; a partial cell (baseline scoring, smoke
    runs) keeps the two rank-derived columns and leaves selectivity empty unless ``strict``.
    """
    cells = {}
    for row in rows:
        key = (row.get("tag", ""), row.get("source") or row.get("id"))
        cells.setdefault(key, []).append(row)
    for key, cell in cells.items():
        complete = (len(cell) == len(STYLES)
                    and len({row["style"] for row in cell}) == len(STYLES))
        if strict and not complete:
            raise ValueError(f"cell {key} has {len(cell)} rows, expected {len(STYLES)} styles")
        for row in cell:
            rank = int(row["target_rank_cpu"])
            row["csd_top1"] = float(rank == 1)
            row["csd_mean_rank"] = float(rank)
            if not complete:
                row.setdefault("nr_r03_selectivity", "")
                continue
            own = float(row["nr_r03_target_style_score"])
            others = [float(q["nr_r03_prediction_" + row["style"]]) for q in cell
                      if q["style"] != row["style"]]
            row["nr_r03_selectivity"] = sum((own > v) + 0.5 * (own == v) for v in others) / len(others)
    return rows


def official_receipt(a5_receipt):
    payload = json.loads(Path(a5_receipt).read_text())
    workers = payload.get("official_workers") or {}
    if set(workers) != {"topiq_nr", "liqe"}:
        raise ValueError(f"official workers missing: {sorted(workers)}")
    frozen = all(worker.get("missing") == 0 and worker.get("scored") == payload["rows"]
                 for worker in workers.values())
    distinct = workers["topiq_nr"]["pid"] != workers["liqe"]["pid"]
    if not (frozen and distinct):
        raise ValueError("official quality workers did not satisfy frozen/distinct-pid receipts")
    return dict(
        frozen=True, distinct_pids=True,
        frozen_reason="both official NR metrics were scored on CPU in their own child process "
                      "with SHA-256 pinned weights and a hash-bound score file",
        rows=payload["rows"], device=payload.get("device"),
        evalbundle=dict(freeze_sha256=payload.get("freeze_sha256"),
                        nr_r03_sha256=payload.get("nr_sha256"),
                        koniq_sha256=payload.get("koniq_sha256"),
                        dino_sha256=payload.get("dino_sha256")),
        inputs_sha256=payload.get("inputs_sha256"),
        output_sha256=payload.get("output_sha256"),
        workers={name: {key: worker.get(key) for key in
                        ("metric", "pid", "protocol", "inventory_sha256", "weights_sha256",
                         "applicable", "scored", "cache_hits", "inferences", "missing")}
                 for name, worker in workers.items()},
        pids=sorted(worker["pid"] for worker in workers.values()))


# ----------------------------------------------------------------------------- modes
def mode_points(args):
    rows = json.loads((WORK / PHASE / "rows.json").read_text())
    for row in rows:
        row.setdefault("reference", f"reference/{row['source']}.png")
    OUT.mkdir(parents=True, exist_ok=True)
    inputs, projected = rows_to_inputs(rows, WORK, OUT / "points_inputs.csv")
    return score_all(inputs, WORK, OUT / "points", args, tag_keys=rows)


def mode_free(args):
    rows = read(args.input)
    OUT.mkdir(parents=True, exist_ok=True)
    inputs, projected = rows_to_inputs(rows, args.asset_root, OUT / "free_inputs.csv")
    return score_all(inputs, Path(args.asset_root), OUT / "free", args, tag_keys=rows)


def score_all(inputs, asset_root, stem, args, tag_keys=None):
    a5_out = stem.with_name(stem.name + "_a5.csv")
    lp_out = stem.with_name(stem.name + "_lpips.csv")
    cc_out = stem.with_name(stem.name + "_clipcsd.csv")
    reuse = getattr(args, "reuse", False)
    if not (reuse and a5_out.is_file()):
        run_a5(inputs, a5_out, args.device, args.batch_size, official=not args.no_official,
               asset_root=asset_root)
    if not (reuse and lp_out.is_file()):
        run_lpips(inputs, lp_out, asset_root=asset_root)
    if not (reuse and cc_out.is_file()):
        run_clipcsd(inputs, cc_out, asset_root=asset_root)
    merged = merge(a5_out, lp_out, cc_out, inputs=inputs)
    metadata = {row.get("id") or f"{row['source']}-{row['tag']}-{row['style']}": row
                for row in (tag_keys or [])}
    enriched = []
    for row in merged:
        base = dict(metadata.get(row["id"], {}))
        base.pop("id", None)
        base.update(row)
        enriched.append(base)
    derive(enriched, strict=bool(args.mode == 'points'))
    return enriched, a5_out


def mode_merge(args):
    rows = merge(args.a5, args.lpips, args.clipcsd, inputs=args.input)
    if args.metadata:
        metadata = {row["id"]: row for row in read(args.metadata)}
        rows = [dict(metadata.get(row["id"], {}), **row) for row in rows]
    derive(rows)
    return rows, args.a5


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", default="points", choices=("points", "free", "merge"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--asset-root", type=Path, default=Path("/"))
    parser.add_argument("--output", type=Path, default=ROOT / "a3_ultralow_points.csv")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--no-official", action="store_true")
    parser.add_argument("--reuse", action="store_true",
                        help="reuse existing backend score tables in the work directory")
    parser.add_argument("--a5", type=Path)
    parser.add_argument("--lpips", type=Path)
    parser.add_argument("--clipcsd", type=Path)
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()

    if args.mode == "points":
        rows, a5_out = mode_points(args)
    elif args.mode == "free":
        if args.input is None:
            parser.error("--mode free needs --input")
        rows, a5_out = mode_free(args)
    else:
        if not (args.a5 and args.lpips and args.clipcsd):
            parser.error("--mode merge needs --a5 --lpips --clipcsd")
        rows, a5_out = mode_merge(args)

    columns = list(dict.fromkeys(list(rows[0])))
    write(args.output, rows, columns)
    receipt = official_receipt(a5_out.with_suffix(".receipt.json"))
    receipt["points"] = str(args.output)
    receipt["points_sha256"] = sha(args.output)
    receipt["rows"] = len(rows)
    receipt["columns"] = len(columns)
    receipt_path = args.output.parent / "official_nr_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({key: receipt[key] for key in
                      ("frozen", "distinct_pids", "rows", "columns", "pids")}, indent=2))
    print(f"wrote {args.output} ({len(rows)} rows, {len(columns)} columns)")


if __name__ == "__main__":
    main()
