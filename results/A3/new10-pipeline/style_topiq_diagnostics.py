"""Export all preference scores and audit FR sensitivity on frozen development data."""
import argparse
import csv
import hashlib
import io
from pathlib import Path

import style_topiq as st
import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def score(rows, mode, spec):
    base, model = st.restore(mode, spec)
    capture = st.Capture(base.to(st.DEVICE).eval())
    estimates = []
    baseline = []
    for batch in DataLoader(st.Images(rows, mode), batch_size=4, num_workers=0):
        tokens, pooled, official = capture.run(batch)
        features = tokens.half().float() if model.arch == "attention" else pooled
        estimates.append(model(features).cpu())
        baseline.append(official.cpu())
    capture.remove()
    return torch.cat(estimates), torch.cat(baseline)


def predict(args, frozen):
    payload = args.input.read_bytes()
    rows = (list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))
            if args.input.suffix.lower() == ".csv" else st.json.loads(payload))
    if not rows:
        raise ValueError("Empty prediction inventory")
    receipt = args.output.with_suffix(".receipt.json")
    protocol = {
        "freeze_sha256": st.sha(st.HERE / "style_topiq_frozen.json"),
        "implementation_sha256": st.sha(Path(__file__)),
        "inference_backend": st.DEVICE,
        "torch_version": str(torch.__version__),
    }
    cache = {}
    if receipt.is_file() and args.output.is_file():
        previous = st.json.loads(receipt.read_bytes())
        if previous["protocol"] == protocol and previous["scores_sha256"] == st.sha(args.output):
            for row in st.csv_rows(args.output):
                cache[prediction_key(row)] = {
                    column: row[column] for column in row
                    if column.startswith(("style_topiq_nr", "style_topiq_fr"))
                }
    images = {}
    references = {}
    for row in rows:
        assert row["style"] in st.STYLES
        for field, fingerprints in (("image", images), ("reference", references)):
            asset = st.ROOT / row[field]
            if asset not in fingerprints:
                fingerprints[asset] = st.sha(asset)
            expected = row.get(f"{field}_sha256")
            if field == "image":
                expected = expected or row.get("sha256")
            if expected and expected != fingerprints[asset]:
                raise ValueError(f"Image SHA-256 mismatch for {asset}")
            row[f"style_topiq_{field}_sha256"] = fingerprints[asset]
    pending = []
    for row in rows:
        key = prediction_key(row)
        if key in cache:
            row.update(cache[key])
        else:
            pending.append(row)
    paths = [dict(target_path=r["image"], reference_path=r["reference"]) for r in pending]
    for mode, spec in frozen["models"].items():
        if not pending:
            break
        predictions, _ = score(paths, mode, spec)
        if not torch.isfinite(predictions).all():
            raise ValueError(f"Non-finite {mode} predictions")
        for row, values in zip(pending, predictions.tolist(), strict=True):
            target = st.STYLES.index(row["style"])
            result = values[target]
            alternatives = values[:target] + values[target+1:]
            stem = f"style_topiq_{mode}"
            row.update({f"{stem}_{s}": v for s, v in zip(st.STYLES, values, strict=True)})
            row[stem] = result
            row[f"{stem}_target_margin"] = result - max(alternatives)
            row[f"{stem}_target_rank"] = 1 + sum(v > result for v in alternatives)
    st.dump_csv(args.output, rows)
    st.dump_json(receipt, {
        "protocol": protocol, "rows": len(rows), "inferences": len(pending),
        "cache_hits": len(rows) - len(pending), "scores_sha256": st.sha(args.output),
        "inventory_sha256": hashlib.sha256(payload).hexdigest(),
    })


def prediction_key(row):
    return row["style"], row["style_topiq_image_sha256"], row["style_topiq_reference_sha256"]


def dev_references(args, frozen):
    rows = sorted(st.split_rows(("dev",))["dev"], key=lambda r:(r["group"],r["id"]))
    for r in rows:
        for role in ("target", "reference"):
            assert st.sha(st.ROOT/r[f"{role}_path"]) == r[f"{role}_sha256"]
    for shift in range(1, len(rows)):
        shifted = rows[shift:] + rows[:shift]
        if all(a["group"] != b["group"] and a["reference_sha256"] != b["reference_sha256"]
               for a,b in zip(rows, shifted, strict=True)):
            break
    else:
        raise ValueError("Could not construct a different-group derangement")
    wrong_rows = [dict(a, reference_path=b["reference_path"]) for a,b in zip(rows, shifted, strict=True)]
    spec = frozen["models"]["fr"]
    correct, official_correct = score(rows, "fr", spec)
    wrong, official_wrong = score(wrong_rows, "fr", spec)
    if spec["init"] != "official":
        official_spec = dict(spec, init="official")
        _, official_correct = score(rows, "fr", official_spec)
        _, official_wrong = score(wrong_rows, "fr", official_spec)
    label = st.labels(rows)
    summaries = []
    for model, a, b in (("Style-TOPIQ-FR",correct,wrong),("official-frozen",official_correct[:,None].repeat(1,10),
                                                        official_wrong[:,None].repeat(1,10))):
        changes = (a-b).abs().mean(dim=0).tolist()
        for style, direct, permuted, change in zip(st.STYLES,st.stats(a,label),st.stats(b,label),changes,strict=True):
            summaries.append(dict(split="dev", model=model, style=style, n=len(rows), rotation_offset=shift,
                                  correct_reference_srcc=direct["srcc"], mismatched_reference_srcc=permuted["srcc"],
                                  mean_abs_score_change=change))
    st.dump_csv(args.output,summaries)
    st.dump_csv(args.output.with_name("style_topiq_fr_dev_reference_pairs.csv"),[
        dict(id=a["id"], group=a["group"], true_reference_sha256=a["reference_sha256"],
             wrong_reference_id=b["id"], wrong_reference_group=b["group"], wrong_reference_sha256=b["reference_sha256"])
        for a,b in zip(rows,shifted,strict=True)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict","dev-references"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    frozen = st.load_frozen()
    if args.action == "predict":
        predict(args,frozen)
    else:
        dev_references(args,frozen)


if __name__ == "__main__":
    main()
