"""Freeze a compact offline panel from the existing sealed Omni pair inventory."""
import csv
import hashlib
import io
import json
from pathlib import Path
import random
from zipfile import ZIP_STORED, ZipFile


BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
A3 = ROOT / "results/A3/new10-pipeline"
OMNI = ROOT / "results/style-modeling-data/dataset/omni"
OLD = ROOT / "results/style-modeling-data/calibration-and-human-audit/human_audit_pairs_key.csv"
STYLES = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami",
          "Oil_Painting", "3D_Chibi", "Rick_Morty", "Ghibli")
STRATA = ("S1_own_vs_high_non_own", "S2_non_own_gap_ge2", "S3_non_own_gap_eq1")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_text(rows):
    tmp = io.StringIO(newline="")
    writer = csv.DictWriter(tmp, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return tmp.getvalue()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    rng = random.Random(20261210)
    prediction_file = A3 / "style_topiq_test_predictions.csv"
    predictions = {r["id"]: r for r in read(prediction_file)}
    index = {r["id"]: r for r in read(OMNI / "image-index.csv")}
    old = read(OLD)
    assert len(predictions) == 333
    pairs = []
    used_groups = set()
    support = {style: [i for i, pred in predictions.items() if pred["author_style"] == style] for style in STYLES}
    # Allocate scarce own-style groups first, without looking at any ranking.
    own = {}
    for style in sorted(STYLES, key=lambda k: (len(support[k]), k)):
        pool = sorted(support[style])
        rng.shuffle(pool)
        picked = []
        for identifier in pool:
            group = index[identifier]["group"]
            if group not in used_groups:
                picked.append(identifier)
                used_groups.add(group)
                if len(picked) == 2:
                    break
        assert len(picked) == 2
        own[style] = tuple(picked)
    for style in STYLES:
        entries = [("within_author_style", own[style])]
        for stratum in STRATA:
            choices = [r for r in old if r["persona_style"] == style and r["stratum"] == stratum]
            rng.shuffle(choices)
            choices.sort(key=lambda r: sum(index[r[col]]["group"] in used_groups for col in ("id_a", "id_b")))
            row = next(r for r in choices if index[r["id_a"]]["group"] != index[r["id_b"]]["group"])
            pair = row["id_a"], row["id_b"]
            entries.append((stratum, pair))
            used_groups.update(index[i]["group"] for i in pair)
        for stratum, pair in entries:
            if rng.random() < 0.5:
                pair = pair[::-1]
            pairs.append(dict(style=style, stratum=stratum, A=pair[0], B=pair[1]))
    rng.shuffle(pairs)
    for i, row in enumerate(pairs, start=1):
        row["pair_id"] = f"O{i:03d}"
        row["repeat_of"] = ""
    repeats = [next(p for p in pairs if p["style"] == style and p["stratum"] == "within_author_style")
               for style in STYLES]
    rng.shuffle(repeats)
    for i, row in enumerate(repeats, start=41):
        pairs.append(dict(row, A=row["B"], B=row["A"], pair_id=f"O{i:03d}", repeat_of=row["pair_id"]))

    inventory = sorted({r[s] for r in pairs for s in ("A", "B")})
    alias = {item: f"media/I{i:03d}.png" for i, item in enumerate(inventory, start=1)}
    key = []
    models = []
    blind = []
    for r in pairs:
        a, b, style = r["A"], r["B"], r["style"]
        key.append(dict(audit_id="", pair_id=r["pair_id"], style=style, stratum=r["stratum"],
                        repeat_of=r["repeat_of"], A_id=a, B_id=b, A_group=index[a]["group"], B_group=index[b]["group"],
                        A_sha256=index[a]["target_sha256"], B_sha256=index[b]["target_sha256"]))
        for name, field in (("Official_TOPIQ_NR", "nr_official_frozen"), ("Style_TOPIQ_NR", f"nr_{style}"),
                            ("Style_TOPIQ_FR", f"fr_{style}"), ("VLM_simulated_persona", f"label_{style}")):
            x, y = (float(predictions[i][field]) for i in (a, b))
            models.append(dict(pair_id=r["pair_id"], model=name, A=x, B=y,
                               prediction="A" if x>y else "B" if x<y else "tie"))
        x, y = (int(predictions[i]["author_style"] == style) for i in (a, b))
        models.append(dict(pair_id=r["pair_id"], model="Author_style_label_only", A=x, B=y,
                           prediction="A" if x>y else "B" if x<y else "tie"))
        blind.append(dict(pair_id=r["pair_id"], style=style, A=alias[a], B=alias[b]))
    panel = sha(json.dumps(key, sort_keys=True).encode())[:24]
    for row in key:
        row["audit_id"] = panel
    html = (BASE / "omni_template.html").read_text(encoding="utf-8").replace(
        "__PAYLOAD__", json.dumps(dict(audit_id=panel, pairs=blind), ensure_ascii=False))
    (BASE / "omni_pairs_private.csv").write_bytes(csv_text(key).encode())
    (BASE / "omni_predictions.csv").write_bytes(csv_text(models).encode())
    with ZipFile(BASE / "Omni-离线盲评.zip", "w", compression=ZIP_STORED) as archive:
        archive.writestr("index.html", html)
        archive.writestr("阅读说明.txt", "解压后，用浏览器双击 index.html。保留 media 文件夹。完成后导出 CSV。")
        for identifier in inventory:
            r, p = index[identifier], predictions[identifier]
            blob = (ROOT / r["target_path"]).read_bytes()
            assert r["training_split"] == "test" and sha(blob) == r["target_sha256"] == p["target_sha256"]
            archive.writestr(alias[identifier], blob)
    receipt = dict(audit_id=panel, primary_pairs=40, hidden_repeats=10, images=len(inventory),
                   source_groups=len({index[i]["group"] for i in inventory}), sealed_test_images=333,
                   original_png_bytes=True, models_sha256=sha((BASE / "omni_predictions.csv").read_bytes()),
                   private_key_sha256=sha((BASE / "omni_pairs_private.csv").read_bytes()),
                   prediction_source_sha256=sha(prediction_file.read_bytes()))
    (BASE / "omni-panel-receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
