"""Train one additional FR content arm with source-isolated within-degradation ranking."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F

import fit_isolated_inputs as isolated
import fr_r03_content as fit

SEEDS = [20261120, 20261121, 20261122]
RANK_WEIGHTS = [.20, .50]
ALPHAS = [0., .25, .5, 1., 2., 4., 8., 16.]
QUANTILES = [.25, .50, .75, .90]
MAX_EPOCHS = 48
PROTOCOL = fit.HERE / "rank_refinement_protocol.md"


def sha_data(x):
    return hashlib.sha256(fit.canonical_bytes(x)).hexdigest()


def make_folds(group_names):
    groups = sorted(set(group_names), key=lambda g: hashlib.sha256(("a4-rank-folds-v1/" + g).encode()).digest())
    assignment = {group: i % 3 for i, group in enumerate(groups)}
    return np.asarray([assignment[g] for g in group_names]), assignment


def train_head(panel, groups, ids, allow_wrong, strength, seed, epochs, held=None):
    torch.manual_seed(seed)
    head = fit.ContentHead(len(panel.names), 64)
    x, y = panel.x[ids], panel.y[ids]
    wrong_ok = torch.as_tensor(allow_wrong[ids], dtype=torch.bool)
    regress_ok = panel.mask[ids].clone()
    regress_ok[:, 1] &= wrong_ok
    normalize_ok = torch.ones_like(regress_ok)
    normalize_ok[:, 1] = wrong_ok
    observed = x[normalize_ok]
    head.mean.copy_(observed.mean(0))
    head.scale.copy_(observed.std(0, unbiased=False).clamp_min(1e-4))
    group_id = torch.as_tensor(groups[ids])
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    gen = torch.Generator().manual_seed(seed)
    best = None
    history = []
    for epoch in range(1, epochs + 1):
        head.train()
        loss_sum = 0.
        n_pairs = 0
        for b in torch.randperm(len(ids), generator=gen).split(64):
            pred = head(x[b])
            target = y[b]
            valid = regress_ok[b]
            absolute = F.smooth_l1_loss(pred[valid], target[valid], beta=.1)
            deg_huber = F.smooth_l1_loss(pred[:, 2], target[:, 2], beta=.1)
            dy = target[:, 2, None] - target[:, 2]
            dp = pred[:, 2, None] - pred[:, 2]
            select = torch.triu((dy.abs() >= .04) & (group_id[b, None] != group_id[b]), diagonal=1)
            pair_loss = F.softplus(-dy[select].sign() * dp[select] / .08).mean() if select.any() else pred.sum() * 0
            n_pairs += int(select.sum())
            wrong = wrong_ok[b]
            between_wrong = F.relu(.20 - pred[wrong, 0] + pred[wrong, 1]).mean() if wrong.any() else pred.sum() * 0
            between = .20 * between_wrong + .10 * F.relu(.08 - pred[:, 0] + pred[:, 2]).mean()
            between = between + .10 * F.relu(.08 - pred[:, :1] + pred[:, 3:]).mean()
            loss = absolute + .50 * deg_huber + strength * pair_loss + between
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite content training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(b)
        sched.step()
        item = dict(epoch=epoch, train_loss=loss_sum / len(ids), cross_source_pairs=n_pairs)
        history.append(item)
        if held is None:
            continue
        held_ids, held_wrong = held
        head.eval()
        with torch.inference_mode():
            c = head(panel.x[held_ids]).numpy()
        corr = float(spearmanr(c[:, 2], panel.archive[held_ids, 2]).statistic)
        valid = held_wrong[held_ids]
        if not valid.any() or not np.isfinite(corr):
            raise ValueError("No usable within-fold wrong references or degraded ranking")
        wins = float((c[valid, 0] > c[valid, 1]).mean())
        crop = float((c[:, 0] > c[:, 3]).mean())
        item.update(degraded_srcc=corr, wrong_win=wins, crop85_win=crop, wrong_n=int(valid.sum()))
        item["score"] = corr - max(0., .90 - wins) - max(0., .65 - crop)
        if epoch >= 8:
            if best is None or item["score"] > best["score"]:
                best = dict(item)
            elif epoch - best["epoch"] >= 7:
                break
    return head.eval(), best, history


def screen(train, records):
    groups = [r.group for r in records]
    folds, assign = make_folds(groups)
    group_numbers = {g: i for i, g in enumerate(sorted(set(groups)))}
    gids = np.asarray([group_numbers[g] for g in groups])
    by_id = {r.id: r.group for r in records}
    wrong = np.asarray([assign[by_id[r.mismatched_id]] for r in records])
    audit = dict(group_assignment=assign, row_assignment_sha256=sha_data([[r.id, int(f), int(w)] for r, f, w in zip(records, folds, wrong, strict=True)]),
                 primary_seed=SEEDS[0], combinations=[])
    for family, panel in train.items():
        for strength in RANK_WEIGHTS:
            runs = []
            for fold in range(3):
                val = np.flatnonzero(folds == fold)
                ids = np.flatnonzero(folds != fold)
                _, best, trace = train_head(panel, gids, ids, wrong != fold, strength, SEEDS[0], MAX_EPOCHS,
                                           (val, wrong == fold))
                runs.append(dict(fold=fold, n_train=len(ids), n_held=len(val), n_train_wrong=int((wrong[ids] != fold).sum()),
                                 n_train_groups=len(set(gids[ids])), n_held_groups=len(set(gids[val])),
                                 best=best, trace=trace))
            result = dict(features=family, rank_strength=strength, folds=runs,
                          mean_score=float(np.mean([r["best"]["score"] for r in runs])),
                          mean_degraded_srcc=float(np.mean([r["best"]["degraded_srcc"] for r in runs])),
                          final_epochs=int(np.median([r["best"]["epoch"] for r in runs])))
            print("train-only CV", family, strength, result["mean_score"], result["final_epochs"], flush=True)
            audit["combinations"].append(result)
    winner = max(audit["combinations"], key=lambda a: (a["mean_score"], a["features"] == "f0", -a["rank_strength"]))
    audit["selected"] = {k: winner[k] for k in ("features", "rank_strength", "final_epochs", "mean_score", "mean_degraded_srcc")}
    return audit, gids


def calibrate(head, train, dev, rows, labels, style, args):
    with torch.inference_mode():
        matched = head(train.x[:, 0]).numpy()
        content = head(dev.x).numpy()
    authors = np.asarray([r["author_style"] for r in rows["train"]])
    by_style = [matched[authors == s] for s in fit.STYLES]
    spread = np.asarray([np.std(v) for v in by_style])
    strengths = {"tied": np.ones_like(spread), "inverse-spread": (np.median(spread) / spread.clip(min=.03)).clip(.5, 2.)}
    folds, _ = make_folds([r["group"] for r in rows["dev"]])
    masks = [np.ones(len(labels), dtype=bool), *(folds != i for i in range(3))]
    base = [fit.metrics(style[m, 0], labels[m])["macro"]["srcc"] for m in masks]
    raw = torch.as_tensor(style)
    c = torch.as_tensor(content[:, :style.shape[1]])
    choices = [[] for _ in masks]
    grid = []
    predictions = {}
    for q in QUANTILES:
        anchors = torch.tensor([float(np.quantile(v, q)) for v in by_style], dtype=head.anchors.dtype)
        for strength, mult in strengths.items():
            for alpha in ALPHAS:
                param = (q, strength, alpha)
                j = fit.hinge(raw, c, anchors, torch.as_tensor(mult * alpha, dtype=head.alphas.dtype)).numpy()
                predictions[param] = j
                for i, mask in enumerate(masks):
                    score = fit.metrics(j[mask, 0], labels[mask])["macro"]["srcc"]
                    win = float((j[mask, 0] > j[mask, 1]).mean())
                    delta = score - base[i]
                    if i == 0:
                        grid.append(dict(q=q, strength=strength, alpha=alpha, delta=delta, win=win))
                    if delta >= -.002:
                        choices[i].append(((win, score, -alpha, strength == "tied", -q), param))
    winners = [max(pool)[1] for pool in choices]
    q, strength, alpha = winners[0]
    args.anchor_quantile, args.strength, args.alpha, args.bootstrap_samples = q, strength, ALPHAS, 2000
    stats, content, joint = fit.calibrate(head, args, train, dev, rows, labels, style)
    if stats["selected_alpha"] != alpha or not np.array_equal(joint, predictions[winners[0]]):
        raise ValueError("Canonical joint calibration disagrees with grid result")
    oof = np.empty_like(joint)
    for fold in range(3):
        oof[folds == fold] = predictions[winners[fold + 1]][folds == fold]
    stats["calibration_diagnostics"] = dict(grid=grid,selected=winners[0],other_two_fold_choices=winners[1:],
        out_of_fold_delta_vs_base=fit.metrics(oof[:, 0], labels)["macro"]["srcc"] - base[0],
        out_of_fold_matched_gt_wrong=fit.strict(oof[:, 0], oof[:, 1]),
        folds_sha256=sha_data([[r["id"], int(f)] for r, f in zip(rows["dev"], folds, strict=True)]))
    return stats, content, joint


def run(args):
    rows, records, labels, style, base, roster_sha = isolated.inputs(args)
    core = json.loads((fit.HERE / "phase14/fit/fr_content_freeze.json").read_bytes())
    if base["checkpoint_sha256"] != core["style_base"]["checkpoint_sha256"] or core["style_base"]["reference_rank_weight"] != .05:
        raise ValueError("Expected frozen FR with reference-ranking loss 0.05")
    def panel(split, family):
        return fit.read_panel(getattr(args, split + "_features"), split, rows[split], records[split], roster_sha, family, "archive")
    train = {k: panel("train", k) for k in ("f0", "f1")}
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".rank-fit-") as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        cv, gids = screen(train, records["train"])
        fit.json_file(stage / "training_group_cv.json", cv)
        elected = cv["selected"]
        family = elected["features"]
        train = train[family]
        dev = panel("dev", family)
        if dev.names != train.names:
            raise ValueError("Feature axes do not match")
        configuration = dict(seeds=SEEDS, feature_set=family, rank_strength=elected["rank_strength"], epochs=elected["final_epochs"],
                             feature_grid=["f0", "f1"], strength_grid=RANK_WEIGHTS, hidden=64, bootstrap_samples=2000,
                             quantiles=QUANTILES, alpha_grid=ALPHAS, max_epochs=MAX_EPOCHS, threads=args.threads)
        protocol = dict(schema=fit.SCHEMA, configuration=configuration, base=base, manifest_sha256=roster_sha,
                        train_features=train.provenance, dev_features=dev.provenance,
                        core_four_selection_sha256=fit.digest(fit.HERE / "phase14/fit/fr_content_freeze.json"),
                        training_cv_sha256=fit.digest(stage / "training_group_cv.json"),
                        code_sha256={name: fit.digest(fit.HERE / name) for name in (Path(__file__).name, "fit_isolated_inputs.py",
                                    "fr_r03_content.py", "compare_runs.py", PROTOCOL.name)}, torch=str(torch.__version__), numpy=np.__version__)
        key = sha_data(protocol)
        runs = []
        for seed in SEEDS:
            ix = np.arange(len(gids))
            head, _, trace = train_head(train, gids, ix, np.ones(len(gids), dtype=bool), elected["rank_strength"], seed, elected["final_epochs"])
            stats, content, joint = calibrate(head, train, dev, rows, labels, style, args)
            pt = stage / f"seed-{seed}.pt"
            torch.save(dict(schema=fit.SCHEMA, styles=list(fit.STYLES), feature_names=train.names,
                       backbone_sha256=fit.KONIQ_SHA, style_checkpoint_sha256=base["checkpoint_sha256"],
                       feature_set=family, hidden=64, seed=seed, epoch=elected["final_epochs"], head=head.state_dict(),
                       dev_eligible=stats["dev_eligible"], protocol_sha256=key), pt)
            restored = fit.load_frozen(pt, feature_names=dev.names, feature_backbone_sha256=fit.KONIQ_SHA,
                                       style_checkpoint_sha256=base["checkpoint_sha256"])
            with torch.inference_mode():
                c = restored(dev.x)
                j = fit.hinge(torch.as_tensor(style), c[:, :style.shape[1]], restored.anchors, restored.alphas)
            if not np.array_equal(c.numpy(), content) or not np.array_equal(j.numpy(), joint):
                raise ValueError("Restored head differs")
            fit.export_predictions(stage / f"dev_predictions_seed-{seed}.csv", records["dev"], content, style, joint)
            met = stage / f"dev_seed-{seed}.json"
            fit.json_file(met, dict(seed=seed, best={"epoch": elected["final_epochs"], "selected_on": "training-only group CV"}, metrics=stats, trace=trace))
            if seed == SEEDS[0]:
                (stage / "fr_r03_content_head.pt").write_bytes(pt.read_bytes())
            run = dict(seed=seed, epoch=elected["final_epochs"], report=met.name,
                    degraded_srcc=stats["content_against_archive"]["degraded"]["srcc"],
                    crop80=stats["content_matched_gt_control"]["crop80"]["win_rate"],
                    joint_vs_wrong=stats["joint_matched_gt_wrong"]["win_rate"],
                    style_macro_srcc=stats["joint_against_pure_style"]["macro"]["srcc"], dev_eligible=stats["dev_eligible"])
            runs.append(run)
            print("dev", run, flush=True)
        across = {k: dict(mean=float(np.mean([r[k] for r in runs])), seed_sample_sd=float(np.std([r[k] for r in runs], ddof=1)))
                  for k in ("degraded_srcc", "crop80", "joint_vs_wrong", "style_macro_srcc")}
        fit.json_file(stage / "fit_report.json", dict(protocol=protocol, protocol_sha256=key, seeds=runs, summary_across_training_seeds=across,
                      frozen_seed=SEEDS[0], frozen_on="Omni training and development only", external_validation="pending",
                      outputs_sha256={f.name: fit.digest(f) for f in sorted(stage.iterdir())}))
        stage.rename(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=fit.HERE / "train_dev.json")
    parser.add_argument("--ratings", type=Path, default=isolated.PROJECTION)
    parser.add_argument("--archive", type=Path, default=fit.ARCHIVE_ROOT)
    for name in ("train-features", "dev-features", "base-run", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    run(args)
