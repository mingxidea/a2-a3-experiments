"""Rescore the four original Kodak rates with the same CPU LPIPS and audit all pair orders."""
import argparse
from collections import Counter, defaultdict
import csv
import importlib.metadata
import importlib.util
from itertools import combinations
import json
import math
import os
from pathlib import Path
import platform
import statistics
from tempfile import TemporaryDirectory

import lpips_score as prior


RATES = tuple(sorted((*prior.OLD, *prior.NEW)))


def winner(a, b):
    return "left" if a < b else "right" if b < a else "tie"


def order_audit(rows, directory):
    counts = defaultdict(Counter)
    per_pair = defaultdict(Counter)
    changes = []
    for source in prior.SOURCES:
        for style in prior.STYLES:
            for left, right in combinations(RATES, 2):
                a, b = rows[source, left, style], rows[source, right, style]
                x = a["lpips_historical"] if a["asset_set"] == "original" else a["lpips_cpu"]
                y = b["lpips_historical"] if b["asset_set"] == "original" else b["lpips_cpu"]
                before, after = winner(x, y), winner(a["lpips_cpu"], b["lpips_cpu"])
                kind = ("old_old" if left in prior.OLD and right in prior.OLD else
                        "new_new" if left in prior.NEW and right in prior.NEW else "old_new")
                outcome = ("unchanged" if before == after else "tie_transition" if "tie" in (before, after)
                           else "strict_reversal")
                for counter in (counts["all"], counts[kind], per_pair[left+"_"+right]):
                    counter.update(("total", outcome))
                    counter["ties_before"] += before == "tie"
                    counter["ties_after"] += after == "tie"
                if outcome != "unchanged":
                    changes.append(dict(source=source, style=style, left_tag=left, right_tag=right, kind=kind,
                                        mixed_left_lpips=x, mixed_right_lpips=y, cpu_left_lpips=a["lpips_cpu"],
                                        cpu_right_lpips=b["lpips_cpu"], prior_winner=before, cpu_winner=after,
                                        outcome=outcome))
    keys = ("total", "unchanged", "strict_reversal", "tie_transition", "ties_before", "ties_after")
    def summarize(groups):
        return {key: {k: counts[k] for k in keys} for key, counts in sorted(groups.items())}
    fields = ("source", "style", "left_tag", "right_tag", "kind", "mixed_left_lpips", "mixed_right_lpips",
              "cpu_left_lpips", "cpu_right_lpips", "prior_winner", "cpu_winner", "outcome")
    path = directory / "lpips_rank_changes.csv"
    staged = path.with_suffix(".csv.part")
    with staged.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(changes)
    staged.replace(path)
    return dict(preceding_values="A3 published LPIPS on original rates; identical CPU scores on new rates",
                unit="all unordered rate pairs within source and style", tie="exact equality",
                lower_lpips_wins=True, change_rows=len(changes), csv_sha256=prior.sha(path),
                by_type=summarize(counts), by_rate_pair=summarize(per_pair))


def differences(errors):
    absolute = sorted(abs(e) for e in errors)
    return dict(n=len(errors), signed_mean=statistics.mean(errors), signed_min=min(errors), signed_max=max(errors),
                absolute_mean=statistics.mean(absolute), absolute_median=statistics.median(absolute),
                absolute_p95_nearest_rank=absolute[math.ceil(.95*len(absolute))-1], absolute_max=absolute[-1])


def run(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    if torch.cuda.is_available():
        raise RuntimeError("Expected CPU-only scoring")
    for name, expected in prior.PINNED.items():
        prior.check(args.old_repo / name, expected)
    prior.check(args.master, prior.MASTER_SHA)
    nr = args.output / "lpips_receipt.json"
    report = json.loads(nr.read_bytes())
    prior.check(Path(prior.__file__), report["script_sha256"])
    prior.check(args.output / "lpips_new960.csv", report["new_csv_sha256"])
    prior.check(args.output / "lpips_controls.csv", report["controls_csv_sha256"])
    if (report["device"] != "cpu" or platform.machine() != report["machine"]
            or any(importlib.metadata.version(k) != v for k, v in report["packages"].items())):
        raise ValueError("CPU or package versions differ between new and old scoring")
    master = prior.read_table(args.master, RATES)
    old = prior.read_table(args.old_repo / "results/A3/kodak24-new10/a3_kodak24_points.csv", prior.OLD)
    new = prior.read_table(args.output / "lpips_new960.csv", prior.NEW)
    with (args.output / "lpips_controls.csv").open(newline="", encoding="utf-8") as stream:
        controls = {r["id"]: float(r["lpips"]) for r in csv.DictReader(stream)}
    spec = importlib.util.spec_from_file_location("historical_cpu_lpips", args.old_repo / "results/A3/rd-k32768/score.py")
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    weights = {Path(k).name: v for k, v in scorer.weights("lpips", args.torch_hub).items()}
    if weights != report["weights_sha256"]:
        raise ValueError("Weights differ from new-rate CPU scoring")
    with TemporaryDirectory(prefix="lpips-unify-import-") as tmp:
        os.environ["CODEC_PROJECT_ROOT"] = tmp
        calc = scorer.build("lpips", args.torch_hub)
    if torch.get_num_threads() != report["threads"]:
        raise ValueError("Different CPU thread settings")
    results, by_rate, all_errors, repeated_controls = {}, defaultdict(list), [], []
    for i, source in enumerate(prior.SOURCES, 1):
        ref = args.new_assets / "results/reference" / (source+".png")
        refsha = prior.sha(ref)
        for tag in RATES:
            for style in prior.STYLES:
                key = (source, tag, style)
                meta = master[key]
                if refsha != meta["reference_sha256"]:
                    raise ValueError(f"Reference differs for {key}")
                hist, delta = None, None
                if tag in prior.OLD:
                    item = old[key]
                    if any(meta[k] != item[k] for k in ("image_sha256", "reference_sha256")):
                        raise ValueError(f"Historical source pair differs: {key}")
                    path = prior.check(args.old_repo / item["image"], meta["image_sha256"])
                    value = float(calc(path, ref, style)["lpips"])
                    hist = float(item["lpips"])
                    delta = value - hist
                    by_rate[tag].append(delta)
                    all_errors.append(delta)
                    if meta["id"] in controls:
                        repeated_controls.append(abs(value - controls[meta["id"]]))
                else:
                    item = new[key]
                    if any(meta[k] != item[k] for k in ("id", "image_sha256", "reference_sha256")):
                        raise ValueError(f"New-rate CPU output differs from manifest: {key}")
                    value = float(item["lpips"])
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite LPIPS for {key}")
                results[key] = dict(id=meta["id"], source=source, style=style, tag=tag, asset_set=meta["asset_set"],
                                    installed_bpp=meta["installed_bpp"], image_sha256=meta["image_sha256"],
                                    reference_sha256=refsha, lpips_historical=hist, lpips_cpu=value,
                                    cpu_minus_historical=delta)
        print(f"Original LPIPS {i*40}/960 ({source})", flush=True)
    if len(repeated_controls) != 40 or max(repeated_controls) != 0:
        raise ValueError("Repeated CPU outputs do not exactly reproduce the preceding 40 CPU controls")
    full = args.output / "lpips_eight_rates.csv"
    prior.csv_file(full, list(results.values()))
    audit = order_audit(results, args.output)
    if audit["by_type"]["all"]["total"] != 6720 or audit["by_type"]["old_old"]["total"] != 1440:
        raise ValueError("Incorrect number of within-source, within-style pairs")
    unified = dict(rows=len(results), old_rows=len(all_errors), new_rows=len(new), lower_is_better=True,
                   new_receipt_sha256=prior.sha(nr), script_sha256=prior.sha(Path(__file__)),
                   full_csv_sha256=prior.sha(full), device="cpu", packages=report["packages"], weights_sha256=weights,
                   control_replay=dict(n=len(repeated_controls), maximum_absolute_difference=max(repeated_controls)),
                   old_cpu_minus_archived=differences(all_errors), old_error_by_rate={k:differences(v) for k,v in by_rate.items()},
                   cpu_mean_lpips_by_rate={t:statistics.mean(r["lpips_cpu"] for r in results.values() if r["tag"]==t)
                                           for t in RATES}, order_audit=audit)
    path = args.output / "lpips_unified_receipt.json"
    staged = path.with_suffix(".json.part")
    staged.write_text(json.dumps(unified, sort_keys=True, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    staged.replace(path)
    print(json.dumps(dict(full_sha=unified["full_csv_sha256"], errors=unified["old_cpu_minus_archived"],
                          comparisons=audit["by_type"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old-repo", "master", "new-assets", "torch-hub", "output"):
        parser.add_argument("--"+name, required=True, type=lambda p: Path(p).resolve())
    run(parser.parse_args())
