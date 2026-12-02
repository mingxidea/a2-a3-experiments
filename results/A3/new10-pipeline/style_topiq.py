"""Train, freeze, test and apply the New10 Style-TOPIQ preference heads."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from preference_model.omni22.new_topiq_fr import bootstrap
from preference_model.omni22.topiq import image_tensor, load_network

OMNI = ROOT / "results/style-modeling-data/dataset/omni"
WEIGHTS = ROOT / "work/topiq/weights"
NR_WEIGHTS = WEIGHTS / "cfanet_nr_koniq_res50-9a73138b.pth"
FR_WEIGHTS = WEIGHTS / "cfanet_fr_kadid_res50-2c4cc61d.pth"
STYLES = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting",
          "3D_Chibi", "Rick_Morty", "Ghibli")
SIZE = 256
SEED = 20261120
COUNTS = {"train": 1529, "dev": 429, "selection": 314, "test": 333}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONDITIONS = {
    "nr": [("official", "attention", "mse", 1, 1),
           ("official", "attention", "mse", 8, 3),
           ("official", "attention", "smooth-plcc", 8, 3)],
    "fr": [("official", "mlp", "mse", 16, 12),
           ("official", "mlp", "smooth-plcc", 16, 12),
           ("official", "attention", "mse", 8, 3),
           ("official", "attention", "smooth-plcc", 8, 3),
           ("transfer-nr", "mlp", "smooth-plcc", 16, 12)],
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def dump_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def dump_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def split_rows(splits):
    index = csv_rows(OMNI / "image-index.csv")
    freeze = {r["id"]: r for r in csv_rows(OMNI / "phase2-split.csv")}
    pairs = {r["id"]: r for r in csv_rows(OMNI / "source_pairs.csv")}
    labels = {r["id"]: r for r in csv_rows(OMNI / "ratings.csv")}
    assert len(index) == len(freeze) == len(pairs) == len(labels) == sum(COUNTS.values())
    assert Counter(r["training_split"] for r in index) == COUNTS
    groups = {}
    hashes = {}
    rows = {split: [] for split in splits}
    for r in index:
        id_ = r["id"]
        f, p = freeze[id_], pairs[id_]
        split = r["training_split"]
        assert r["phase2_split"] == f["split"] == {"train":"train", "dev":"train", "selection":"val", "test":"test"}[split]
        assert r["group"] == f["group"] and r["target_path"] == f["path"]
        assert groups.setdefault(r["group"], split) == split
        assert p["src_id"] == id_.replace("/tar/","/src/")
        assert (p["target_sha256"], p["source_sha256"]) == (r["target_sha256"], r["reference_sha256"])
        for digest in (r["target_sha256"], r["reference_sha256"]):
            assert hashes.setdefault(digest, split) == split
        if split in rows:
            raw = [int(labels[id_][s]) for s in STYLES]
            assert all(v in range(1, 11) for v in raw)
            rows[split].append(dict(r, scores=[(v-1)/9 for v in raw]))
    return rows


class Images(Dataset):
    def __init__(self, rows, mode):
        self.rows = rows
        self.mode = mode

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        target = image_tensor(ROOT / row["target_path"], SIZE)
        if self.mode == "nr":
            return target
        return target, image_tensor(ROOT / row["reference_path"], SIZE)


def make_network(mode, init):
    if mode == "nr":
        assert sha(NR_WEIGHTS).startswith("9a73138b")
        return load_network(weights=NR_WEIGHTS)
    return bootstrap(FR_WEIGHTS if init == "official" else NR_WEIGHTS,
                     "official-fr" if init == "official" else "transfer-nr")[0]


class Capture:
    """Collect official pre-head features and per-scale tokens in one forward."""
    def __init__(self, net):
        self.tokens = []
        self.pooled = None
        self.hooks = [m.register_forward_hook(self.scale) for m in net.sa_attn_blks]
        self.hooks.append(net.score_linear.register_forward_pre_hook(self.pool))
        self.net = net

    def scale(self, module, args, result):
        self.tokens.append(result.transpose(0, 1).contiguous())

    def pool(self, module, args):
        self.pooled = args[0]

    def run(self, batch):
        self.tokens.clear()
        output = self.net(batch.to(DEVICE)) if isinstance(batch, torch.Tensor) else self.net(*(x.to(DEVICE) for x in batch))
        return torch.stack(self.tokens, dim=1), self.pooled, output.reshape(-1)

    def remove(self):
        for hook in self.hooks:
            hook.remove()


def feature_stamp(mode, init, rows):
    obj = [sha(Path(__file__)), mode, init, SIZE, str(torch.__version__),
           sha(FR_WEIGHTS if mode == "fr" and init == "official" else NR_WEIGHTS),
           [[r["id"], r["target_sha256"], r["reference_sha256"]] for r in rows]]
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()


@torch.no_grad()
def extract(net, mode, init, split, rows, cache, want_tokens):
    path = cache / (feature_stamp(mode, init, rows) + ".pt")
    if path.is_file() and split == "dev":
        data = torch.load(path, map_location="cpu", weights_only=True)
        if len(data["official"]) == len(rows) and (not want_tokens or "tokens" in data):
            return data
    for r in rows:
        for role in ("target", "reference") if mode == "fr" else ("target",):
            if sha(ROOT / r[f"{role}_path"]) != r[f"{role}_sha256"]:
                raise ValueError(f"Image hash mismatch: {r['id']} {role}")
    net.to(DEVICE).eval()
    capture = Capture(net)
    loader = DataLoader(Images(rows, mode), batch_size=6 if mode == "nr" else 4, num_workers=0)
    parts = {"pooled": [], "official": []}
    if want_tokens:
        parts["tokens"] = []
    started = time.monotonic()
    for batch_index, batch in enumerate(loader, 1):
        tokens, pooled, output = capture.run(batch)
        parts["pooled"].append(pooled.cpu())
        parts["official"].append(output.cpu())
        if want_tokens:
            parts["tokens"].append(tokens.cpu().half())
        if batch_index % 64 == 0 or batch_index == len(loader):
            print(f"{mode} {init} {split} features {batch_index}/{len(loader)} ({time.monotonic()-started:.1f}s)", flush=True)
    capture.remove()
    data = {field: torch.cat(items) for field, items in parts.items()}
    assert all(torch.isfinite(t).all() for t in data.values())
    if split == "dev":
        torch.save(data, path)
    return data


class Preference(nn.Module):
    def __init__(self, base, arch):
        super().__init__()
        self.arch = arch
        self.head = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Dropout(.10), nn.Linear(64, len(STYLES)))
        if arch == "attention":
            import copy
            self.cross = copy.deepcopy(base.attn_blks)
            self.pool = copy.deepcopy(base.attn_pool)

    def forward(self, x):
        if self.arch == "attention":
            scales = x.unbind(dim=1)
            query = scales[0].transpose(0, 1)
            for block, value in zip(self.cross, scales[1:], strict=True):
                query = block(query, value.transpose(0, 1))
            x = self.pool(query).mean(dim=0)
        return self.head(x).sigmoid()


def stats(pred, labels):
    def finite(v):
        return float(v) if np.isfinite(v) else None
    y = labels.cpu().numpy()
    x = pred.cpu().numpy()
    return [dict(srcc=finite(spearmanr(x[:, j], y[:, j]).statistic),
                 plcc=finite(pearsonr(x[:, j].astype("float64"), y[:, j].astype("float64")).statistic),
                 rmse=float(np.sqrt(np.mean((x[:, j]-y[:, j])**2))),
                 prediction_mean=float(x[:, j].mean()), prediction_std=float(x[:, j].std()),
                 prediction_min=float(x[:, j].min()), prediction_max=float(x[:, j].max()))
            for j in range(len(STYLES))]


def batch_loss(pred, target, loss_name):
    if loss_name == "mse":
        return F.mse_loss(pred, target)
    p = pred - pred.mean(dim=0)
    y = target - target.mean(dim=0)
    cross = (p*y).sum(dim=0)
    norm = p.square().sum(dim=0).clamp_min(1e-6).sqrt() * y.square().sum(dim=0).clamp_min(1e-6).sqrt()
    return F.smooth_l1_loss(pred, target) + .5 * (1 - (cross / norm).mean())


@torch.no_grad()
def infer(model, x):
    model.eval()
    return torch.cat([model(batch.to(DEVICE, dtype=torch.float32)).cpu() for batch in x.split(32)])


def labels(rows):
    return torch.tensor([r["scores"] for r in rows], dtype=torch.float32)


def features(data, arch):
    return data["tokens" if arch == "attention" else "pooled"]


def train_condition(mode, settings, base, train, dev, y, target):
    torch.manual_seed(SEED)
    init, arch, loss_name, batch_size, epochs = settings
    name = f"{mode}-{init}-{arch}-{loss_name}-b{batch_size}"
    model = Preference(base, arch).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = features(train, arch)
    optimizer_steps = epochs * ((len(x) + batch_size - 1) // batch_size)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=optimizer_steps)
    gen = torch.Generator().manual_seed(SEED)
    best, trace = None, []
    for epoch in range(1, epochs+1):
        model.train()
        loss_sum = 0
        permutation = torch.randperm(len(x), generator=gen)
        for batch in permutation.split(batch_size):
            pred = model(x[batch].to(DEVICE, dtype=torch.float32))
            loss = batch_loss(pred, y[batch].to(DEVICE), loss_name)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            schedule.step()
            loss_sum += float(loss.detach()) * len(batch)
        metric = stats(infer(model, features(dev, arch)), target)
        macro = float(np.mean([m["srcc"] for m in metric]))
        record = dict(name=name, mode=mode, init=init, arch=arch, loss=loss_name,
                      batch=batch_size, epoch=epoch, srcc=macro, train_loss=loss_sum/len(x), metrics=metric)
        trace.append(record)
        print(f"{name} epoch {epoch}/{epochs} SRCC {macro:.5f}", flush=True)
        if best is None or macro > best[0]["srcc"]:
            best = (record, {k: t.detach().cpu().half() for k, t in model.state_dict().items()})
    return best, trace


def metric_rows(mode, split, variant, measures, count):
    return [dict(model=mode, split=split, variant=variant, style=s, n=count, **m)
            for s, m in zip(STYLES, measures, strict=True)]


def train(args):
    if (HERE / "style_topiq_frozen.json").exists():
        raise RuntimeError("Selection already frozen")
    rows = split_rows(("train","dev"))
    y, target = labels(rows["train"]), labels(rows["dev"])
    report, traces, frozen = [], [], {}
    for mode, conditions in CONDITIONS.items():
        best = None
        for init in dict.fromkeys(settings[0] for settings in conditions):
            base = make_network(mode, init)
            options = [c for c in conditions if c[0] == init]
            want_tokens = any(c[1] == "attention" for c in options)
            train_data = extract(base, mode, init, "train", rows["train"], args.cache, want_tokens)
            dev_data = extract(base, mode, init, "dev", rows["dev"], args.cache, want_tokens)
            base.to("cpu")
            report.extend(metric_rows(mode, "dev", f"{init}-frozen", stats(
                dev_data["official"][:,None].repeat(1,len(STYLES)), target), len(target)))
            for condition in options:
                result, trace = train_condition(mode, condition, base, train_data, dev_data, y, target)
                record, state = result
                traces.extend(trace)
                report.extend(metric_rows(mode, "dev", record["name"], record["metrics"], len(target)))
                if best is None or record["srcc"] > best[0]["srcc"]:
                    best = result
            del train_data, dev_data, base
        record, state = best
        ckpt = HERE / f"style_topiq_{mode}.pt"
        torch.save(state, ckpt)
        # Select models using exactly the stored precision, with no test access.
        base = make_network(mode, record["init"])
        dev_data = extract(base, mode, record["init"], "dev", rows["dev"], args.cache, record["arch"]=="attention")
        model = Preference(base, record["arch"]).to(DEVICE)
        model.load_state_dict(state, strict=True)
        validated = stats(infer(model, features(dev_data, record["arch"])), target)
        report.extend(metric_rows(mode, "dev", "selected", validated, len(target)))
        frozen[mode] = dict(record, checkpoint=ckpt.name, checkpoint_sha256=sha(ckpt))
        del model, base, dev_data
    dump_csv(HERE / "topiq_training_report.csv", report)
    dump_json(HERE / "style_topiq_dev_trace.json", traces)
    tracked = [OMNI / n for n in ("image-index.csv","phase2-split.csv","source_pairs.csv","ratings.csv")]
    tracked += [NR_WEIGHTS, FR_WEIGHTS, Path(__file__)]
    dump_json(HERE / "style_topiq_frozen.json", dict(models=frozen, styles=STYLES, seed=SEED, test_used=0,
              split_counts=COUNTS, input_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in tracked}))


def load_frozen():
    data = json.loads((HERE / "style_topiq_frozen.json").read_bytes())
    assert list(STYLES) == data["styles"]
    for path, digest in data["input_sha256"].items():
        assert sha(ROOT / path) == digest, path
    return data


def restore(mode, spec):
    base = make_network(mode, spec["init"])
    model = Preference(base, spec["arch"]).to(DEVICE).eval()
    ckpt = HERE / spec["checkpoint"]
    assert sha(ckpt) == spec["checkpoint_sha256"]
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
    return base, model


def test(args):
    data = load_frozen()
    seal = HERE / "style_topiq_test_receipt.json"
    if seal.exists():
        raise RuntimeError("The frozen heads have already opened the test split")
    with seal.open("x", encoding="utf-8") as stream:
        json.dump(dict(status="started", freeze_sha256=sha(HERE/"style_topiq_frozen.json")),stream)
    rows = split_rows(("test",))["test"]
    y = labels(rows)
    report = csv_rows(HERE / "topiq_training_report.csv")
    predictions = [dict(id=r["id"], group=r["group"], author_style=r["author_style"],
                        target_sha256=r["target_sha256"], reference_sha256=r["reference_sha256"]) for r in rows]
    for mode, spec in data["models"].items():
        base, model = restore(mode, spec)
        x = extract(base, mode, spec["init"], "test", rows, args.cache, spec["arch"]=="attention")
        p = infer(model, features(x, spec["arch"]))
        report.extend(metric_rows(mode, "test", "selected", stats(p,y), len(y)))
        if spec["init"] == "official":
            baseline = x["official"]
        else:
            base.to("cpu")
            official = make_network(mode, "official")
            baseline = extract(official, mode, "official", "test", rows, args.cache, False)["official"]
            del official
        report.extend(metric_rows(mode, "test", "official-frozen", stats(baseline[:,None].repeat(1,len(STYLES)),y),len(y)))
        for i, row in enumerate(predictions):
            row[f"{mode}_official_frozen"] = float(baseline[i])
            row.update({f"{mode}_{style}":float(p[i,j]) for j,style in enumerate(STYLES)})
            row.update({f"label_{style}":float(y[i,j]) for j,style in enumerate(STYLES)})
        del base, model, x
    dump_csv(HERE / "topiq_training_report.csv", report)
    dump_csv(HERE / "style_topiq_test_predictions.csv", predictions)
    dump_json(seal, dict(status="complete", tested=len(rows), freeze_sha256=sha(HERE/"style_topiq_frozen.json"),
                         predictions_sha256=sha(HERE/"style_topiq_test_predictions.csv")))


@torch.no_grad()
def predict(args):
    data = load_frozen()
    rows = csv_rows(args.input) if args.input.suffix == ".csv" else json.loads(args.input.read_bytes())
    assert rows
    refs = {}
    for row in rows:
        assert row["style"] in STYLES
        image = ROOT / row["image"]
        assert image.is_file()
        expected = row.get("image_sha256") or row.get("sha256")
        row["style_topiq_image_sha256"] = sha(image)
        if expected:
            assert expected == row["style_topiq_image_sha256"], image
        ref = ROOT / row["reference"]
        if ref not in refs:
            refs[ref] = sha(ref)
        row["style_topiq_reference_sha256"] = refs[ref]
        if row.get("reference_sha256"):
            assert refs[ref] == row["reference_sha256"], ref
    xs = [dict(target_path=r["image"], reference_path=r["reference"]) for r in rows]
    for mode, spec in data["models"].items():
        base, model = restore(mode, spec)
        cap = Capture(base.to(DEVICE).eval())
        preds = []
        for batch in DataLoader(Images(xs,mode), batch_size=4, num_workers=0):
            tokens, pooled, _ = cap.run(batch)
            input_ = tokens.half().float() if model.arch == "attention" else pooled
            preds.extend(model(input_).cpu().tolist())
        cap.remove()
        for row, values in zip(rows,preds,strict=True):
            row[f"style_topiq_{mode}"] = values[STYLES.index(row["style"])]
        del base,model,cap
    dump_csv(args.output,rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train","test","predict"))
    parser.add_argument("--cache",type=Path,default=Path(tempfile.gettempdir()) / "a3-new10-topiq")
    parser.add_argument("--input",type=Path)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    args.cache.mkdir(parents=True,exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    globals()[args.action](args)


if __name__ == "__main__":
    main()
