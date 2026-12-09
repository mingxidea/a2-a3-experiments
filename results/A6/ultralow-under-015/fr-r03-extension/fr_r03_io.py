"""Shared file contracts for the Kodak24 intact R03 extension."""
import csv
import hashlib
import io
import itertools
import json
import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
A6_REL = Path("results/A6/ultralow-under-015")
A4_REL = Path("results/A4/kodak-final")
ARCHIVE_REL = A4_REL / "evaluation/kodak24_8rate_full_metrics_r03.csv"
FREEZE_REL = A4_REL / "r03_frozen.json"
BASE = "4c9c46bda2cd0a27ca06fc3298e2b0f986cff6bc"
ARCHIVE_BLOB = "44e48d6c2c95bd29447557a4de7fd6ab2b07fb7b"
PINS = {
    "freeze": "727c4a9a918f1b50a94b607f90c21d0d43302b8ef02d8289d7bacab77ce3e5a7",
    "fr": "8ccd1fe673d02fdfc06a4d74dbbd8925324fb5327d739f8ecd16d788471bbecb",
    "content": "8a61ed3364a358b8d10260333d08ee831e0169ab165adfdae27db4c79bba8630",
    "selection": "867bebcc574050683bd61f0990a88a9398509a1be57bf4a44622b493a64bb359",
    "nr": "ed434f0fe1d28ed260f9eedb78c5a23e0184b2996571430fedb179a98d9e431b",
    "koniq": "9a73138beb3748dd6a83365610ac88fa1cd53225342c77fc9ed44a3be461354c",
    "anchors": "d4db8fb282a15975b4d6f67f25020855e2711b1af370b3fd82f93cb6aa453313",
    "alphas": "184cf038ac8ce17c4255f1d561c744255aeddc70573f045077d83e3a859945ca",
    "coefficients": "8f4b1fefb89366a448018cdf4232d169b78febc97e27af2ead8aa1ecc0773696",
}
KONIQ = "cfanet_nr_koniq_res50-9a73138b.pth"
STYLES = (
    "Vector",
    "Pop_Art",
    "LEGO",
    "Line",
    "Poly",
    "Origami",
    "Oil_Painting",
    "3D_Chibi",
    "Rick_Morty",
    "Ghibli",
)
TAGS = ("R_text", "R005", "R0075", "R010", "R015", "R020", "R035", "R055", "R080", "R120", "R160", "R220")
SOURCES = tuple(f"kodim{i:02d}" for i in range(1, 25))
STYLE, CONTENT, JOINT = "fr_r03_target_style_score", "fr_r03_content_prediction", "fr_r03_target_joint_score"
HINGE, FS, JS = "fr_r03_hinge_penalty", "fr_r03_style_selectivity", "fr_r03_joint_selectivity"
NR, NS = "nr_r03_target_style_score", "nr_r03_selectivity"
FR_COLS = [f"fr_r03_style_prediction_{s}" for s in STYLES]
JOINT_COLS = [f"fr_r03_joint_prediction_{s}" for s in STYLES]
NR_COLS = [f"nr_r03_prediction_{s}" for s in STYLES]
VECTOR_COLS = [*NR_COLS, *FR_COLS, *JOINT_COLS, CONTENT]
SCALARS = [STYLE, CONTENT, JOINT, HINGE, FS, JS, NR, NS]
BACKGROUND = [
    "dino_mix",
    "dino_cls",
    "lpips_cpu",
    "clip_i_cpu",
    "official_topiq_nr_cpu",
    "liqe_cpu",
    "csd_top1",
]
LOW = "a3_ultralow_fr_r03_points.csv"
FULL = "kodak24_12rate_fr_r03_points.csv"
SUMMARY = "summary_12rate_fr_r03.csv"
GAINS = "paired_gains_fr_r03_ultralow.csv"
BY_STYLE = "fr_r03_by_style_12rate.csv"
MONO = "fr_r03_monotonicity_12rate.csv"
BENCH = "benchmark_005_to_220_fr_content.csv"
FIGS = (
    "01_fr_r03_12rate_overview",
    "02_target_style_12rate_complete",
    "03_fr_r03_ultralow_paired_gains",
    "04_fr_r03_12rate_style_heatmap",
)
BENCH_FIG = "05_budget_fr_r03_content"
SEED = 20261208
RATE_PAIRS = (
    ("R005", "R_text"),
    ("R0075", "R005"),
    ("R010", "R0075"),
    ("R010", "R015"),
    ("R015", "R_text"),
    ("R220", "R_text"),
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, strict=True))


def write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".part") as f:
        tmp = Path(f.name)
        f.write(data)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_csv(path, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_bytes(path, buf.getvalue().encode("utf-8"))


def write_json(path, data):
    write_bytes(path, (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def key(row):
    return row["source"], row["tag"], row["style"]


def grid(rows, tags):
    index = {key(r): r for r in rows}
    require(
        len(rows) == len(index) and set(index) == set(itertools.product(SOURCES, tags, STYLES)),
        f"Incomplete or duplicate grid for {tags}",
    )
    return index


class ImageStore(ExitStack):
    """Read loose PNG files and ZIP members in place, verifying the actual file bytes."""

    def __init__(self):
        super().__init__()
        self.zips = {}

    def raw(self, root, name, expected):
        outer, sep, inner = str(name).partition("!/")
        relative = Path(outer)
        require(not relative.anchor and ".." not in relative.parts, f"Invalid manifest path: {name}")
        # Published asset directories can be mounted through a Windows junction.
        # Resolve the file under that mount and still enforce its pinned byte hash.
        path = (Path(root) / relative).resolve()
        if sep:
            if path not in self.zips:
                self.zips[path] = self.enter_context(ZipFile(path))
            data = self.zips[path].read(inner)
        else:
            data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == expected, f"Image SHA-256 differs: {name}")
        return data

    def rgb(self, root, name, expected):
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(self.raw(root, name, expected))) as im:
            return ImageOps.exif_transpose(im).convert("RGB")


def input_maps(a6, archive):
    require(git_blob(archive.read_bytes()) == ARCHIVE_BLOB, "A4 historical CSV Git blob differs")
    hist = grid(read_csv(archive), TAGS[4:])
    images = grid(read_csv(a6 / "receiver-images.csv"), TAGS[:4])
    points = grid(read_csv(a6 / "a3_ultralow_points.csv"), TAGS[:4])
    ref_sha = {}
    for (source, _, _), row in hist.items():
        require(
            ref_sha.setdefault(source, row["reference_sha256"]) == row["reference_sha256"],
            f"A4 reference identity differs within {source}",
        )
    for k, row in points.items():
        require(
            row["image_sha256"] == images[k]["sha256"] and row["reference_sha256"] == ref_sha[k[0]],
            f"A4/A6 image identity differs: {k}",
        )
    require(len(set(ref_sha.values())) == len(SOURCES), "Duplicate Kodak references")
    return hist, images, points, ref_sha


def selectivity(rows):
    """Compare each on-target image against nine competitors on the same prediction head."""
    groups = {}
    for row in rows:
        groups.setdefault((row["source"], row["tag"]), {})[row["style"]] = row
    for siblings in groups.values():
        ordered = [siblings[s] for s in STYLES]
        for columns, field in ((FR_COLS, FS), (JOINT_COLS, JS), (NR_COLS, NS)):
            values = np.asarray([[r[c] for c in columns] for r in ordered], dtype=np.float64)
            diag = np.diag(values)
            wins = (values < diag).sum(axis=0) + 0.5 * ((values == diag).sum(axis=0) - 1)
            for row, value in zip(ordered, wins / 9, strict=True):
                row[field] = float(value)


def check_scores(rows):
    values = np.asarray([[r[c] for c in VECTOR_COLS] for r in rows], dtype=np.float64)
    require(np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all(), "Invalid R03 score")
    fr, joint = values[:, 10:20], values[:, 20:30]
    require((joint <= fr + 1e-6).all(), "Unilateral hinge increased a score")
    for row in rows:
        i = STYLES.index(row["style"])
        for target, col in ((STYLE, FR_COLS[i]), (JOINT, JOINT_COLS[i]), (NR, NR_COLS[i])):
            require(
                float(row[target]) == float(row[col]),
                f"Target does not match its head: {row['id']}, {target}",
            )
        require(
            abs(float(row[HINGE]) - (float(row[STYLE]) - float(row[JOINT]))) <= 1e-12,
            f"Hinge deduction differs: {row['id']}",
        )
