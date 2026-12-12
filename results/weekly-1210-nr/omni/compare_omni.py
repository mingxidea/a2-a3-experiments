"""Compare frozen quality and preference predictions on the same Omni test images."""
from collections import defaultdict
import argparse
import json
import numpy as np
from scipy.stats import rankdata, kendalltau

from score_omni import A3, BASE, MANIFEST, OUT, ROOT, STYLES, WORK, read, sha, write

NAMES = {
    "official_nr": "Official TOPIQ-NR",
    "official_fr": "Official TOPIQ-FR",
    "a3_style_nr": "A3 Style-TOPIQ-NR",
    "a3_style_fr": "A3 Style-TOPIQ-FR",
    "r03": "R03 Style-TOPIQ-NR",
    "tech": "Tech-TOPIQ-NR",
    "liqe": "LIQE",
    "qualiclip": "QualiCLIP",
    "qrealign": "Q-ReAlign",
}
METRICS = ("SRCC", "PLCC", "KRCC")
BASELINE = "official_nr"
SEED = 1210


def extract():
    manifest = read(MANIFEST)
    a3_path = A3 / "style_topiq_test_predictions.csv"
    archived = {r["id"]: r for r in read(a3_path)}
    output = {model: {} for model in NAMES}
    provenance = {key: {"origin": "SHA-bound test archive", "source_sha256": sha(a3_path)}
                  for key in list(NAMES)[:4]}
    for row in manifest:
        rid = row["id"]
        a = archived[rid]
        assert a["target_sha256"] == row["image_sha256"] and a["reference_sha256"] == row["reference_sha256"]
        for model, col in (("official_nr", "nr_official_frozen"), ("official_fr", "fr_official_frozen")):
            output[model][rid] = (float(a[col]),)*len(STYLES)
        for model, prefix in (("a3_style_nr", "nr_"), ("a3_style_fr", "fr_")):
            output[model][rid] = [float(a[prefix + s]) for s in STYLES]
    ids = {m["id"]: m for m in manifest}
    for model in list(NAMES)[4:]:
        path = WORK / f"{model}.csv"
        if not path.is_file():
            continue
        predicted = read(path)
        assert len({r["id"] for r in predicted}) == len(predicted)
        for row in predicted:
            rid = row["id"]
            assert row["image_sha256"] == ids[rid]["image_sha256"]
            output[model][rid] = ([float(row["prediction_"+s]) for s in STYLES] if model == "r03"
                                  else (float(row["score"]),)*len(STYLES))
        provenance[model] = {"origin": "actual local inference", "source_sha256": sha(path)}
    raw = []
    for row in manifest:
        rid = row["id"]
        data = {k: row[k] for k in ("id", "group", "author_style", "image_sha256", "reference_sha256")}
        data.update({f"label_{s}": int(row[f"label_{s}"]) for s in STYLES})
        for model in NAMES:
            values = output[model].get(rid, [""]*len(STYLES))
            if model in ("official_nr", "official_fr", "tech", "liqe", "qualiclip", "qrealign"):
                data[model] = values[0]
            else:
                data.update({f"{model}_{style}": v for style, v in zip(STYLES, values)})
        raw.append(data)
    return manifest, output, provenance, raw


def correlations(target, predictions):
    # predictions has shape image × method × persona.
    def cosine(a, b):
        a = a - a.mean(axis=0, keepdims=True)
        b = b - b.mean(axis=0, keepdims=True)
        return (a*b).sum(axis=0) / np.sqrt((a*a).sum(axis=0)*(b*b).sum(axis=0))
    linear = cosine(target[:, None, :], predictions)
    rank = cosine(rankdata(target, axis=0)[:, None, :], rankdata(predictions, axis=0))
    kendall = np.array([[kendalltau(target[:, s], predictions[:, j, s]).statistic
                         for s in range(predictions.shape[2])] for j in range(predictions.shape[1])])
    return np.stack([rank,linear,kendall], axis=1)


def group_draws(groups, reps):
    sets = list(groups.values())
    rng = np.random.default_rng(SEED)
    return (np.concatenate([sets[i] for i in row]) for row in
            rng.integers(len(sets), size=(reps, len(sets))))


def validate_r03_manifest(test):
    training = ROOT / "work/r03-learning/train_dev.json"
    protocol_path = WORK / "r03-protocol.json"
    if not training.is_file() or not protocol_path.is_file():
        return {"status":"training manifest or inference protocol not available"}
    tr = json.loads(training.read_bytes())
    model_proto = json.loads(protocol_path.read_bytes())
    train_rows = [row for fold in ("train", "dev") for row in tr["splits"][fold]]
    digest = sha(training)
    match = model_proto["protocol"].get("input_sha256") == digest
    overlaps = {
        "ids": len({r["id"] for r in train_rows} & {r["id"] for r in test}),
        "source_groups": len({r["group"] for r in train_rows} & {r["group"] for r in test}),
        "image_and_reference_hashes": len({r[k] for r in train_rows for k in ("target_sha256","reference_sha256")}
                                           & {r[k] for r in test for k in ("image_sha256","reference_sha256")}),
    }
    assert len(train_rows) == 1958 and not any(overlaps.values())
    return {"checkpoint_training_manifest_sha256_matches": match, "local_training_manifest_sha256": digest,
            "checkpoint_training_manifest_sha256":model_proto["protocol"].get("input_sha256"),
            "training_manifest_fold_counts":tr["counts"], "overlaps":overlaps,
            "checkpoint_sha256":model_proto["checkpoint_sha256"]}


def main(reps):
    manifest, out, meta, raw = extract()
    write(OUT / "per-image-predictions.csv", raw)
    groups = defaultdict(list)
    for i, row in enumerate(manifest):
        groups[row["group"]].append(i)
    available = [model for model in NAMES if len(out[model]) == len(manifest)]
    target = np.array([[int(r["label_"+s]) for s in STYLES] for r in manifest])
    preds = np.array([[out[m][r["id"]] for m in available] for r in manifest])
    vals = correlations(target,preds)
    assert np.isfinite(vals).all()
    boot = np.array([correlations(target[ix],preds[ix]) for ix in group_draws(groups,reps)])
    assert np.isfinite(boot).all()
    base = available.index(BASELINE)
    style_rows, macro_rows, paired, paired_style = [], [], [], []
    for j, name in enumerate(available):
        for k, metric in enumerate(METRICS):
            for s, style in enumerate(STYLES):
                ci = np.quantile(boot[:,j,k,s], [.025,.975])
                style_rows.append(dict(model=name, persona=style, metric=metric, n=len(manifest),
                                       source_groups=len(groups), value=vals[j,k,s], ci95_low=ci[0],ci95_high=ci[1]))
            macro = vals[j,k].mean()
            ci = np.quantile(boot[:,j,k,:].mean(axis=1), [.025,.975])
            macro_rows.append(dict(model=name, label=NAMES[name], metric=metric, n=len(manifest),
                                   source_groups=len(groups), macro=macro, ci95_low=ci[0],ci95_high=ci[1]))
            for b in dict.fromkeys((base,available.index("r03") if "r03" in available else base)):
                if j == b:
                    continue
                delta = vals[j,k].mean()-vals[b,k].mean()
                ci = np.quantile((boot[:,j,k,:]-boot[:,b,k,:]).mean(axis=1), [.025,.975])
                paired.append(dict(model=name, baseline=available[b], metric=metric, n=len(manifest),
                                   source_groups=len(groups), difference=delta, ci95_low=ci[0],ci95_high=ci[1]))
                for s, style in enumerate(STYLES):
                    limits = np.quantile(boot[:,j,k,s]-boot[:,b,k,s], [.025,.975])
                    paired_style.append(dict(model=name, baseline=available[b], persona=style, metric=metric,
                                             n=len(manifest), source_groups=len(groups),
                                             difference=vals[j,k,s]-vals[b,k,s],
                                             ci95_low=limits[0], ci95_high=limits[1]))
    write(OUT/"per-persona.csv", style_rows)
    write(OUT/"paired-per-persona-differences.csv", paired_style)
    write(OUT/"macro-correlations.csv", macro_rows)
    write(OUT/"paired-macro-differences.csv", paired)
    coverage = [dict(model=m,label=NAMES[m],n=len(out[m]),expected=len(manifest),
                     status=("complete" if m in available else "not_scored" if not out[m] else "partial"),
                     **{k:meta.get(m,{}).get(k,"") for k in ("origin","source_sha256")}) for m in NAMES]
    write(OUT/"coverage.csv",coverage)
    (OUT/"analysis-receipt.json").write_text(json.dumps(
        dict(bootstrap_replicates=reps, seed=SEED, n=len(manifest), source_groups=len(groups),
             all_models_same_exact_test_panel=available, raw_labels="unmodified 1-10",
             r03_overlap_check=validate_r03_manifest(manifest),
             output_sha256={name:sha(OUT/name) for name in ("per-image-predictions.csv","per-persona.csv",
                            "macro-correlations.csv","paired-macro-differences.csv","paired-per-persona-differences.csv","coverage.csv")}),indent=2)+"\n",
        encoding="utf8")
    for row in macro_rows:
        if row["metric"] == "SRCC":
            print(row["label"], round(row["macro"],4), (round(row["ci95_low"],4),round(row["ci95_high"],4)))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap",type=int,default=2000)
    main(parser.parse_args().bootstrap)


