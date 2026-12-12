"""Attach official Qwen score snapshots to fixed human panels by image SHA and target style."""
import argparse
from collections import Counter
import json
from pathlib import Path

from build_omni import BASE, ROOT, csv_text, read, sha


MODEL = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
WEIGHTS = "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"
QWEN = BASE.parent / "qwen"
KODAK_KEY = ROOT / "results/A5/human-rate-audit/human_rate_audit_pairs_key.csv"
FIELDS = ("A_sha256", "B_sha256")


def score(value):
    if value is None or value == "":
        return None, "unparsed"
    if isinstance(value, bool):
        return None, "invalid"
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None, "invalid"
    if 1 <= number <= 10 and number.is_integer():
        return int(number), "ok"
    return None, "invalid"


def winner(a, b):
    return "A" if a > b else "B" if b > a else "tie"


def pair_row(row, model, a, b):
    x, ax = a
    y, by = b
    valid = ax == by == "ok"
    status = "ok" if valid else "invalid" if "invalid" in (ax, by) else "unparsed" if "unparsed" in (ax, by) else "missing"
    return dict(audit_id=row["audit_id"], pair_id=row["pair_id"], style=row["style"],
                **{k:row[k] for k in FIELDS}, model=model, A=x, B=y,
                prediction=winner(x,y) if valid else "", status=status, A_status=ax, B_status=by)


def locate(rows, model, lookup):
    return [pair_row(row, model, *(lookup(row[s], row["style"]) for s in FIELDS)) for row in rows]


def jsonl(path):
    if not path.is_file():
        return [], None, 0
    raw = path.read_bytes()
    parsed = []
    invalid_lines = 0
    for line in raw.splitlines():
        try:
            doc = json.loads(line)
            if not isinstance(doc, dict):
                raise ValueError("Expected an object")
            parsed.append(doc)
        except (UnicodeDecodeError, ValueError):
            invalid_lines += 1
    return parsed, sha(raw), invalid_lines


def index_scores(path, *, single=False, fixture=False):
    raw, digest, invalid_lines = jsonl(path)
    indexed, conflicts = {}, set()
    off_variant = Counter()
    for r in raw:
        if not single and r.get("variant") != "original_order":
            off_variant[r.get("variant", "missing")] += 1
            continue
        digest_image = r.get("image_sha256")
        if not isinstance(digest_image, str) or len(digest_image) != 64:
            invalid_lines += 1
            continue
        runtime = r.get("runtime") or {}
        pinned = (runtime.get("model") == MODEL and runtime.get("revision") == REVISION
                  and runtime.get("weights_sha256") == WEIGHTS)
        parsed = r.get("ratings")
        styles = [r.get("style")] if single else r.get("style_order")
        if not isinstance(styles, list) or any(not isinstance(style, str) for style in styles):
            invalid_lines += 1
            continue
        for style in styles:
            val = r.get("rating") if single else parsed.get(style) if isinstance(parsed,dict) else None
            item = score(val) if pinned or fixture else (None,"invalid")
            key = (digest_image, style)
            if indexed.setdefault(key,item) != item:
                conflicts.add(key)
    for key in conflicts:
        indexed[key] = (None,"invalid")
    return indexed, dict(input_sha256=digest, input_rows=len(raw), invalid_input_rows=invalid_lines,
                         indexed_images=len({key[0] for key in indexed}),
                         indexed_image_style_keys=len(indexed), conflict_keys=len(conflicts),
                         excluded_variants=dict(off_variant))


def index_kodak(path):
    table = {}
    rows = read(path) if path.is_file() else []
    for r in rows:
        values = (score(r["A_qwen"]),score(r["B_qwen"]))
        expected = winner(values[0][0],values[1][0]) if all(v[1] == "ok" for v in values) else "unparsed"
        if r["qwen_winner"] != expected:
            values = ((None,"invalid"),(None,"invalid"))
        for k, v in zip(FIELDS, values):
            key = r[k], r["style"]
            if table.setdefault(key,v) != v:
                table[key] = (None,"invalid")
    return table, dict(input_sha256=sha(path.read_bytes()) if path.is_file() else None,
                       input_rows=len(rows), indexed_images=len({key[0] for key in table}),
                       indexed_image_style_keys=len(table))


def coverage(rows, key):
    first = {r["pair_id"] for r in key if not r.get("repeat_of")}
    pairs = {r["pair_id"]:r for r in key}
    source_status = Counter()
    for row in rows:
        actual = pairs[row["pair_id"]]
        for side in ("A","B"):
            k = (row[f"{side}_sha256"], actual["style"], row[f"{side}_status"])
            source_status[k] = 1
    return dict(primary_pairs=dict(Counter(r["status"] for r in rows if r["pair_id"] in first)),
                primary_valid_true_ties=sum(r["pair_id"] in first and r["status"]=="ok" and r["prediction"]=="tie" for r in rows),
                complete_panel_pairs=dict(Counter(r["status"] for r in rows)),
                distinct_image_style_keys=dict(Counter(k[2] for k in source_status)))


def build(args):
    omni_key, kodak_key = read(BASE / "omni_pairs_private.csv"), read(KODAK_KEY)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = {"input_class":"software_fixture" if args.fixture else "official_model", "models":{}}
    v2_path = BASE / "omni_v2_pairs_private.csv"
    omni_v2 = read(v2_path) if v2_path.is_file() else []
    if omni_v2:
        identity = lambda rows: [{k:v for k,v in r.items() if k!="audit_id"} for r in rows]
        if identity(omni_key) != identity(omni_v2):
            raise ValueError("V2 must keep original image SHA, requested style, and A/B sides")
    for panel, kind, key, path, model in (
        ("omni","multi",omni_key,args.omni,"Official_Qwen3VL2B_multi_style"),
        ("omni","single",omni_key,args.single,"Official_Qwen3VL2B_single_style"),
        ("kodak","kodak",kodak_key,args.kodak,"Official_Qwen3VL2B_multi_style")):
        if path is None:
            continue
        table, evidence = index_kodak(path) if kind=="kodak" else index_scores(path,single=kind=="single",fixture=args.fixture)
        rows = locate(key,model,lambda digest,style:table.get((digest,style),(None,"missing")))
        for row in rows:
            row["provenance"] = "software_fixture" if args.fixture else "official_model"
        out = output / f"{panel}_qwen_{kind}_supplement.csv"
        out.write_bytes(csv_text(rows).encode())
        compatible = None
        if panel=="omni" and omni_v2:
            compatible = output / f"omni_v2_qwen_{kind}_supplement.csv"
            compatible.write_bytes(csv_text([dict(row,audit_id=key_v2["audit_id"])
                                              for row,key_v2 in zip(rows,omni_v2)]).encode())
        report["models"][f"{panel}/{kind}"] = dict(**evidence, **coverage(rows,key),
                                                  expected_upstream_cases=333 if kind=="multi" else 60 if kind=="kodak"
                                                  else len({(row[side],row["style"]) for row in key
                                                            if not row.get("repeat_of") for side in FIELDS}),
                                                  supplement_sha256=sha(out.read_bytes()),
                                                  v2_supplement_sha256=sha(compatible.read_bytes()) if compatible else None)
    (output / "qwen_supplement_coverage.json").write_text(json.dumps(report, indent=2),encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omni", type=Path, default=QWEN / "official-qwen3-vl-2b.jsonl")
    parser.add_argument("--kodak", type=Path, default=QWEN / "official-kodak-pair-preferences.csv")
    parser.add_argument("--single", type=Path, default=QWEN / "official-persona40.jsonl")
    parser.add_argument("--output", type=Path, default=BASE)
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    if args.fixture and args.output.resolve().is_relative_to(BASE):
        parser.error("Fixture artifacts must be written outside the human results directory")
    build(args)


if __name__ == "__main__":
    main()
