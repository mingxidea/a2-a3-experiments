"""Verify the eight release checks against files on disk, the archives and the Git checkout."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

import aggregate_fr_r03_12rate as agg
import fr_r03_io as io


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=io.REPO, help="Frozen model code and archive")
    p.add_argument("--git-repo", type=Path, default=io.REPO, help="Git checkout containing this extension")
    p.add_argument("--a6", type=Path, default=io.HERE.parent)
    p.add_argument("--artifact-root", type=Path)
    p.add_argument("--weight-dir", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--reference-dir", type=Path)
    p.add_argument("--anchor-dir", type=Path)
    p.add_argument("--baseline-root", type=Path)
    p.add_argument("--out", type=Path, default=io.HERE)
    a = p.parse_args()
    a.repo = a.repo.resolve()
    a.artifact_root = a.artifact_root or a.repo
    a.weight_dir = a.weight_dir or a.repo / "work/topiq/weights"
    a.archive = a.archive or a.repo / io.ARCHIVE_REL
    a.reference_dir = a.reference_dir or a.repo / "experiments/kodak_style_routes/full24/input/sources"
    a.anchor_dir = a.anchor_dir or a.repo / "results/A5/a3-lowrate-images"
    a.baseline_root = a.baseline_root or a.repo
    return a


def same_rows(actual, expected, keys):
    def index(rows):
        return {tuple(str(r[k]) for k in keys): r for r in rows}

    got, want = index(actual), index(expected)
    io.require(
        len(actual) == len(got) == len(expected) == len(want) and got.keys() == want.keys(),
        f"Row keys differ for {keys}",
    )
    for k, r in want.items():
        a = got[k]
        io.require(a.keys() == r.keys(), f"Columns differ at {k}")
        for c, v in r.items():
            if isinstance(v, (float, int, np.number)):
                io.require(
                    np.isfinite(float(a[c])) and abs(float(a[c]) - float(v)) <= 1e-12,
                    f"Value differs: {k}, {c}",
                )
            else:
                io.require(str(a[c]) == str(v), f"Metadata differs: {k}, {c}")


class Audit:
    def __init__(self, a):
        self.a = a

    def frozen_assets(self):
        a = self.a
        self.receipt = json.loads((a.out / "inference_receipt.json").read_bytes())
        lock_path = a.artifact_root / io.FREEZE_REL
        io.require(io.sha(lock_path) == io.PINS["freeze"], "Freeze SHA-256 differs")
        lock = json.loads(lock_path.read_bytes())
        paths = {k: a.artifact_root / lock[k]["path"] for k in ("fr", "nr", "content")}
        paths.update(
            selection=a.artifact_root / lock["content"]["selection_receipt_path"],
            koniq=a.weight_dir / io.KONIQ,
        )
        io.require(all(io.sha(p) == io.PINS[k] for k, p in paths.items()), "One or more frozen assets differ")
        sel = json.loads(paths["selection"].read_bytes())
        coefs = sel["coefficients"]
        coef_sha = hashlib.sha256(
            json.dumps(coefs, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
        io.require(
            coef_sha == io.PINS["coefficients"] and tuple(coefs["style_order"]) == io.STYLES,
            "Coefficient JSON or ordering differs",
        )
        for name, col in (("anchors", "tau"), ("alphas", "alpha")):
            io.require(
                hashlib.sha256(np.asarray(coefs[col], dtype="<f4").tobytes()).hexdigest() == io.PINS[name],
                f"{name} does not match the byte lock",
            )
        self.hist, self.images, self.points, refs = io.input_maps(a.a6, a.archive)
        expected_hashes = {f"{s}-{t}/{p}": r["sha256"] for (s, t, p), r in self.images.items()}
        io.require(
            self.receipt["image_sha256"] == expected_hashes and self.receipt["reference_sha256"] == refs,
            "Receipt image/reference inventory differs",
        )
        with io.ImageStore() as store:
            for r in self.images.values():
                store.raw(a.a6, r["path"], r["sha256"])
            for s, h in refs.items():
                store.raw(a.reference_dir, s + ".png", h)
        checked = self.receipt["input_tables_sha256"]
        for n in (
            "receiver-images.csv",
            "a3_ultralow_points.csv",
            "summary_12rate_full_spectrum.csv",
            "benchmark_005_to_220_frontiers.csv",
            "packet_audit_a3r4.csv",
        ):
            io.require(checked[n] == io.sha(a.a6 / n), f"Input table changed: {n}")
        # These blob identifiers bind the A6 joins to the published pre-extension tables.
        for n, h in {
            "receiver-images.csv": "e6d32f99a35567c1d980085acc7ca42b7f52b611",
            "a3_ultralow_points.csv": "1a897d319519eda66bd40811487907ebf381c555",
            "summary_12rate_full_spectrum.csv": "fad911bce30b43778c645061da4e430b410d2e92",
            "benchmark_005_to_220_frontiers.csv": "eda787d961c009e9fe11615b368d828e6721c10d",
        }.items():
            io.require(io.git_blob((a.a6 / n).read_bytes()) == h, f"Frozen A6 Git blob differs: {n}")
        io.require(
            checked[a.archive.name] == io.sha(a.archive)
            and self.receipt["historical_git_blob"] == io.ARCHIVE_BLOB,
            "A4 archive does not match the receipt",
        )
        return "6 pinned files, 3 calibration hashes, A4 Git blob, 960 receiver PNGs and 24 Kodak originals"

    def regression(self):
        a = self.a
        p = json.loads((a.out / "phase0_regression_check.json").read_bytes())
        nr, fr = p["nr"], p["fr"]
        io.require(
            p["status"] == "PASS"
            and p["tolerance"] == 1e-5
            and (nr["source"], nr["images"], nr["scalars"]) == ("kodim03", 40, 400)
            and 0 <= nr["max_abs_diff"] <= 1e-5,
            "NR Phase 0 failed",
        )
        io.require(
            nr["max_abs_diff"] == self.receipt["phase0"]["nr_max_abs_diff"]
            and fr["max_abs_diff"] == self.receipt["phase0"]["fr_max_abs_diff"],
            "Phase 0 receipts disagree",
        )
        io.require(
            len(fr["anchors"]) == len({r["id"] for r in fr["anchors"]}) == fr["images"]
            and fr["scalars"] == 21 * fr["images"],
            "FR anchor count differs",
        )
        if fr["images"]:
            index = {r["id"]: r for r in self.hist.values() if r["tag"] == "R015"}
            with io.ImageStore() as store:
                for r in fr["anchors"]:
                    io.require(
                        r["image_sha256"] == index[r["id"]]["image_sha256"], "FR anchor ID/hash differs"
                    )
                    store.raw(a.anchor_dir, r["image_path"], r["image_sha256"])
            maximum = max(max(r[k] for k in ("style_max", "joint_max", "content")) for r in fr["anchors"])
            io.require(
                maximum == fr["max_abs_diff"] and 0 <= maximum <= 1e-5 and fr["status"] == "checked",
                "FR overlap failed",
            )
        else:
            io.require(
                fr["status"] == "unavailable" and fr["max_abs_diff"] is None and fr["note"],
                "Missing R015 overlap explanation",
            )
        return f"NR {nr['scalars']} values max={nr['max_abs_diff']:.9g}, FR {fr['scalars']} values max={fr['max_abs_diff']}"

    def counts(self):
        a = self.a
        self.low = io.read_csv(a.out / io.LOW)
        self.full = io.read_csv(a.out / io.FULL)
        self.summary = io.read_csv(a.out / io.SUMMARY)
        io.grid(self.low, io.TAGS[:4])
        io.grid(self.full, io.TAGS)
        io.require([r["tag"] for r in self.summary] == list(io.TAGS), "Summary tag count/order differs")
        strings = {"id", "source", "style", "tag", "image_path", "image_sha256", "reference_sha256"}
        for group in (self.low, self.full, self.summary):
            nums = set(group[0]) - strings
            io.require(
                np.isfinite(np.asarray([[r[k] for k in nums] for r in group], dtype=float)).all(),
                "Non-finite numeric field",
            )
            io.require(all(all(str(v).strip() for v in r.values()) for r in group), "Empty field")
        self.merged = agg.merge(a.a6, a.archive, a.out)
        same_rows(self.full, self.merged, ("source", "tag", "style"))
        return "960 new rows, 2880 full rows, 12 summaries, complete finite keyed grids"

    def bounds(self):
        for group in (self.low, self.full):
            io.check_scores(group)
            idx = io.grid(group, io.TAGS[:4] if len(group) == 960 else io.TAGS)
            for (src, tag, style), r in idx.items():
                for cols, rate in ((io.FR_COLS, io.FS), (io.JOINT_COLS, io.JS), (io.NR_COLS, io.NS)):
                    col = cols[io.STYLES.index(style)]
                    target = float(r[col])
                    others = [float(idx[src, tag, s][col]) for s in io.STYLES if s != style]
                    fraction = sum((target > x) + 0.5 * (target == x) for x in others) / 9
                    io.require(abs(float(r[rate]) - fraction) < 1e-12, "Cross-style pairing differs")
        return "31 bounded scores per image, target and all 10 joint inequalities, 25920 cross-style pairs per head"

    def summary_alignment(self):
        a = self.a
        summary, paired, styles, mono = agg.summarize(self.merged)
        self.expected = {io.SUMMARY: summary, io.GAINS: paired, io.BY_STYLE: styles, io.MONO: mono}
        for name, keys in (
            (io.SUMMARY, ("tag",)),
            (io.GAINS, ("left", "right", "metric")),
            (io.BY_STYLE, ("style", "tag")),
            (io.MONO, ("scope", "metric")),
        ):
            same_rows(io.read_csv(a.out / name), self.expected[name], keys)
        io.require(
            len(paired) == 30
            and all(r["wins"] + r["ties"] + r["losses"] == r["n_pairs"] == 240 for r in paired),
            "Paired contrasts do not cover 240 matched images",
        )
        io.require(
            len(styles) == 120
            and len(mono) == 14
            and all(
                r["wins"] + r["ties"] + r["losses"]
                == r["n_pairs"]
                == (15840 if r["scope"] == "full_12" else 2400)
                for r in mono
            ),
            "Invalid style grid or monotonicity denominator",
        )
        errors = agg.alignment(self.summary, a.a6)
        io.require(max(errors.values()) <= 1e-8, "A6 twelve-rate alignment failed")
        b = self.receipt["baseline"]
        if b["status"] == "scored":
            plan = agg.benchmark_inputs(a.a6, a.baseline_root)
            io.require(
                plan["status"] == "available" and b["manifests_sha256"] == plan["manifests"],
                "Baseline inputs differ",
            )
            inventory = plan["inventory"]
            seen = set()
            with io.ImageStore() as store:
                for r in b["records"]:
                    key = (r["codec"], r["variant"], r["setting"], r["source"])
                    item = inventory[key]
                    io.require(
                        key not in seen and r["image_sha256"] == item["sha256"] and 0 <= r["content"] <= 1,
                        f"Invalid baseline record: {key}",
                    )
                    store.raw(item["folder"], item["path"], item["sha256"])
                    seen.add(key)
            io.require(
                seen == set(inventory) and len(seen) == b["images"] == 24 * b["configurations"],
                "Incomplete or duplicated baseline inference",
            )
            self.expected[io.BENCH] = agg.benchmark_table(a.a6, b["records"], summary)
            same_rows(io.read_csv(a.out / io.BENCH), self.expected[io.BENCH], ("budget", "codec"))
        else:
            io.require(
                b["status"] == "unavailable" and b["missing"], "Missing baseline inventory explanation"
            )
        return f"maximum absolute errors {errors}; source-paired tables verified; baseline {b['status']}"

    def figures(self):
        a = self.a
        readme = (a.out / "README.md").read_text(encoding="utf-8")
        tables = agg.report_tables(
            self.expected[io.SUMMARY],
            self.expected[io.GAINS],
            self.expected[io.MONO],
            self.expected.get(io.BENCH),
        )
        expected_lines = [line for table in tables.values() for line in table.splitlines()]
        actual_lines = [line for line in readme.splitlines() if line.startswith("|")]
        io.require(
            actual_lines == expected_lines,
            "README table cells differ from CSV statistics at display precision",
        )
        names = list(io.FIGS)
        if io.BENCH in self.expected:
            names.append(io.BENCH_FIG)
        files = {n + suffix for n in names for suffix in (".pdf", ".png")}
        io.require(set(self.receipt["figure_outputs_sha256"]) == files, "Figure inventory differs")
        for name in names:
            png, pdf = [a.out / (name + suffix) for suffix in (".png", ".pdf")]
            for path in (png, pdf):
                io.require(
                    path.stat().st_size > 1000
                    and io.sha(path) == self.receipt["figure_outputs_sha256"][path.name],
                    f"Figure file differs: {path.name}",
                )
                io.require(f"({path.name})" in readme, "README figure link missing")
            with Image.open(png) as im:
                io.require(
                    im.format == "PNG"
                    and min(im.size) > 1000
                    and all(abs(v - 300) < 0.1 for v in im.info["dpi"]),
                    "PNG dimensions or DPI differ",
                )
                im.verify()
            data = pdf.read_bytes()
            io.require(
                data.startswith(b"%PDF-")
                and data.rstrip().endswith(b"%%EOF")
                and b"/FontFile2" in data
                and not re.search(rb"/Subtype\s*/Image\b", data),
                "Expected a vector PDF with embedded TrueType fonts",
            )
        return f"{len(names)} x 300-dpi PNG and vector PDF, {len(tables)} README tables match CSVs"

    def guard(self):
        a = self.a
        repo = a.git_repo.resolve()
        rel = (io.A6_REL / "fr-r03-extension").as_posix() + "/"
        io.require(
            a.out.resolve() == (repo / rel).resolve(),
            "Verification must run against the deliverable in its Git checkout",
        )

        def git(*args):
            return subprocess.check_output(["git", "-C", str(repo), *args])

        git("merge-base", "--is-ancestor", io.BASE, "HEAD")
        # This working branch already contained two published A6 figure updates before this extension.
        start = "5eb01733d2b1eeb00b38e5ef7761eda012615b0e"
        if subprocess.run(
            ["git", "-C", str(repo), "merge-base", "--is-ancestor", start, "HEAD"], capture_output=True
        ).returncode:
            start = io.BASE
        changed = (
            git("diff", "--name-only", "--no-renames", "-z", start, "--", "results").decode().split("\0")
        )
        status = (
            git("status", "--porcelain=v1", "--no-renames", "-z", "--untracked-files=all", "--", "results")
            .decode()
            .split("\0")
        )
        changed.extend(s[3:] for s in status if s)
        protected = [
            p
            for p in changed
            if re.match(r"^results/A[2345]|^results/A6/ultralow-under-015/", p) and not p.startswith(rel)
        ]
        io.require(not protected, f"Protected files differ: {protected[:8]}")
        return f"git status and diff against {start[:12]} preserve all protected paths"

    def reproducible(self):
        a = self.a
        r = self.receipt
        e = r["environment"]
        scope = dict(conditions=["intact"], retrained=False, rerendered=False, historical_gate_enforced=False)
        io.require(
            r["base_commit"] == io.BASE
            and r["scope"] == scope
            and r["frozen_sha256"] == io.PINS
            and tuple(r["styles"]) == io.STYLES,
            "Frozen protocol differs",
        )
        io.require(
            e["dtype"] == "float32"
            and e["cudnn_deterministic"]
            and not any(e[k] for k in ("cudnn_benchmark", "matmul_tf32", "cudnn_tf32"))
            and all(
                e[k]
                for k in (
                    "python",
                    "platform",
                    "torch",
                    "pillow",
                    "numpy",
                    "device",
                    "device_name",
                    "pyiqa",
                    "torchvision",
                )
            ),
            "Incomplete FP32 runtime",
        )
        io.require(
            "cuda_runtime" in e
            and "cudnn" in e
            and e["batch_size"] > 0
            and e["threads"] > 0
            and r["timings_seconds"]["total"] >= r["timings_seconds"]["inference_960"] > 0,
            "Runtime or timings incomplete",
        )
        replay = r["nr_replay"]
        io.require(
            replay["images"] == 960
            and replay["scalars"] == 9600
            and 0 <= replay["target_max_abs_diff"] <= replay["max_abs_diff"] <= 1e-5,
            "NR replay metadata differs",
        )
        sel = json.loads(
            (
                a.artifact_root
                / json.loads((a.artifact_root / io.FREEZE_REL).read_bytes())["content"][
                    "selection_receipt_path"
                ]
            ).read_bytes()
        )
        io.require(
            r["calibration"]["feature_kind"] == "f0"
            and len(sel["feature_names"]) == 35
            and r["calibration"]["feature_names"] == sel["feature_names"],
            "F0 feature inventory differs",
        )
        model_files = r["model_sources_sha256"]
        required = {
            "results/A4/kodak-final/kodak_models.py",
            "fr-r02/fr_content.py",
            "results/A4/phase1-topiq-r03/fr_r03_content.py",
            "results/A4/phase1-topiq-r03/fr_r03_features.py",
        }
        io.require(
            required <= set(model_files) and all(io.sha(a.repo / p) == h for p, h in model_files.items()),
            "Loaded frozen source files differ",
        )
        required_files = {io.FULL, io.SUMMARY, io.GAINS, io.MONO, io.BY_STYLE, "README.md"}
        if r["baseline"]["status"] == "scored":
            required_files.add(io.BENCH)
        io.require(
            set(r["outputs_sha256"]) == {io.LOW, "phase0_regression_check.json"}
            and set(r["analysis_outputs_sha256"]) == required_files,
            "Output manifest incomplete",
        )
        for group in ("outputs_sha256", "analysis_outputs_sha256", "figure_outputs_sha256"):
            io.require(
                all(io.sha(a.out / n) == h for n, h in r[group].items()), f"Output digest differs: {group}"
            )
        return f"FP32 {e['device_name']}, complete file manifests, intact-only scope, NR replay {replay['max_abs_diff']:.3g}"


def main(a):
    audit = Audit(a)
    checks = (
        ("FROZEN_ASSETS_SHA256", audit.frozen_assets),
        ("PHASE0_REGRESSION", audit.regression),
        ("ROW_COUNTS_AND_KEYS", audit.counts),
        ("SCORE_BOUNDS_AND_HINGE", audit.bounds),
        ("SUMMARY_12RATE_ALIGNMENT", audit.summary_alignment),
        ("FIGURES_COMPLETE", audit.figures),
        ("NON_DESTRUCTIVE_GUARD", audit.guard),
        ("REPRODUCIBLE_RECEIPT", audit.reproducible),
    )
    lines = []
    for name, check in checks:
        try:
            detail = check()
        except Exception as error:
            lines.append(f"[FAIL] {name}  {error}")
            io.write_bytes(a.out / "verification.log", ("\n".join(lines) + "\n").encode())
            raise
        line = f"[PASS] {name}  {detail}"
        print(line, flush=True)
        lines.append(line)
    io.write_bytes(a.out / "verification.log", ("\n".join(lines) + "\n8/8 PASS\n").encode())


if __name__ == "__main__":
    main(options())
