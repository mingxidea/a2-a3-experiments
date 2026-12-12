"""Run the existing frozen codec scoring worker on audited image/reference pairs."""
import argparse
import importlib.util
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace


def replace_retry(temporary, path):
    for attempt in range(10):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.1)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--hub", type=Path, required=True)
    parser.add_argument("--metric", required=True)
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    src = root / "results/weekly-1210-codecs/score_panel.py"
    spec = importlib.util.spec_from_file_location("codec_worker", src)
    panel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(panel)
    rows = panel.read(args.input)
    for row in rows:
        for name in ("image", "reference"):
            if panel.sha(Path(row[name])) != row[name + "_sha256"]:
                raise ValueError(f"Unverified image/reference: {row['id']}/{name}")
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.device == "cuda":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        import sys
        import torch
        from PIL import Image

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if args.metric == "dino":
            from types import ModuleType
            a5 = root / "results/A5/decoupled-eval"
            area = root / "work/a6-fr-r03/input/results/A4"
            sys.path[:0] = [str(a5), str(area / "phase1-topiq-r03"), str(area / "phase0-audit")]
            sys.modules.setdefault("fcntl", ModuleType("fcntl"))
            from a5_runtime import Dino
            model = Dino({"base": area, "teacher": root / "work/models/sc/dinov2-base"}, "cuda")
            weights = model.hashes
            refs = {}

            def features(path):
                with Image.open(path) as image:
                    return model.features([image.convert("RGB")])

            def measure(row):
                reference = row["reference_sha256"]
                if reference not in refs:
                    refs[reference] = features(row["reference"])
                scores = model.pair(features(row["image"]), refs[reference])
                return {name: value.item() for name, value in scores.items()}

        elif args.metric == "clipcsd":
            import sys
            sys.path.insert(0, str(root / "a6work"))
            os.environ["CLIPCSD_ROOT"] = str(root)
            import clip_csd_a6 as compat
            compat._numpy2_pickle_compat()
            compat._transformers5_clip_compat()
            compat._transformers5_processor_compat()
            from style_condition.encoders import load_encoder, weights_fingerprint
            from experiments.codec_demo.edition_style_eval import similarity_scorer, target_result
            style_similarity = similarity_scorer(root)
            clip = load_encoder("clip_b32", "cuda")
            weights = {key: weights_fingerprint(key) for key in ("clip_b32", "csd")}
            refs = {}

            def embedding(path):
                with Image.open(path) as image:
                    return clip([image])[0]

            def measure(row):
                reference = row["reference_sha256"]
                if reference not in refs:
                    refs[reference] = embedding(row["reference"])
                similarity = style_similarity([row["image"]])[0]
                csd, rank, _ = target_result(similarity, row["style"])
                return dict(clip_i_cpu=float(embedding(row["image"]) @ refs[reference]),
                            csd_cpu=float(csd), csd_top1=float(rank == 1))
        elif args.metric == "style_nr":
            import sys
            from types import ModuleType
            artifacts = root / "work/a6-fr-r03/input"
            a4 = artifacts / "results/A4"
            config = a4 / "kodak-final/r03_frozen.json"
            lock = json.loads(config.read_bytes())
            a5 = root / "results/A5/decoupled-eval"
            sys.path[:0] = [str(x) for x in (a5, a4 / "kodak-final", a4 / "phase1-topiq-r03",
                                             a4 / "phase0-audit", artifacts, artifacts / "fr-r02",
                                             artifacts / "style-topiq-r01-training")]
            sys.modules.setdefault("fcntl", ModuleType("fcntl"))
            from a5_runtime import FREEZE_SHA, KONIQ_SHA, NR_SHA, STYLES, check
            from kodak_models import style_model, style_scores
            check(config, FREEZE_SHA)
            checkpoint = check(artifacts / lock["nr"]["path"], NR_SHA)
            koniq = check(root / "work/topiq/weights/cfanet_nr_koniq_res50-9a73138b.pth", KONIQ_SHA)
            os.environ["A4_TOPIQ_WEIGHTS"] = str(koniq.parent)
            model = style_model(artifacts, checkpoint, NR_SHA, "nr", "cuda")
            weights = {checkpoint.name: NR_SHA, koniq.name: KONIQ_SHA, config.name: FREEZE_SHA}

            def measure(row):
                with Image.open(row["image"]) as image:
                    result = style_scores(model, [image.convert("RGB")], None, "cuda")[0].tolist()
                scores = {f"nr_r03_prediction_{style}": value for style, value in zip(STYLES, result)}
                scores["nr_r03_target_style_score"] = scores["nr_r03_prediction_" + row["style"]]
                return scores
        elif args.metric == "fr_stage0":
            stage = root / "work/weekly-1210-fr/upstream/stage0"
            sys.path.insert(0, str(stage))
            from baseline import FullReference
            model = FullReference("cuda", args.hub, include_rgb_ms=True)
            weights = model.weights

            def measure(row):
                scores = model.score(row["image"], row["reference"])
                return {k: scores[k] for k in ("dists", "ms_ssim", "ms_ssim_rgb")}

        else:
            raise ValueError("GPU scoring supports dino, clipcsd, style_nr and fr_stage0")

        path = args.cache / f"{args.metric}.json"
        values = json.loads(path.read_bytes()) if path.exists() else {}
        with torch.inference_mode():
            for row in rows:
                key = row["image_sha256"] + "/" + row["reference_sha256"]
                if key not in values:
                    values[key] = measure(row)
                    temporary = path.with_suffix(".tmp")
                    temporary.write_text(json.dumps(values), encoding="utf-8")
                    replace_retry(temporary, path)
        receipt = dict(metric=args.metric, torch=torch.__version__, cuda=torch.version.cuda,
                       device=torch.cuda.get_device_name(), pid=os.getpid(), weights=weights,
                       rows=len(rows), current_keys=len(values), tf32=False,
                       input_sha256=panel.sha(args.input))
        path.with_suffix(".receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        return
    if args.metric == "clipcsd":
        import sys
        import torch
        sys.path.insert(0, str(root / "a6work"))
        os.environ["CLIPCSD_ROOT"] = str(root)
        import clip_csd_a6 as worker
        if args.serial:
            torch.backends.mkldnn.enabled = False
        scorers = worker.load("cpu", threads=1)
        cache = args.cache / "clipcsd.json"
        values = json.loads(cache.read_bytes()) if cache.exists() else {}
        for row in rows:
            key = row["image_sha256"] + "/" + row["reference_sha256"]
            if key not in values:
                record = worker.score_rows(scorers, [row], root)[0]
                record.pop("id")
                record["csd_top1"] = float(record["target_rank_cpu"] == 1)
                values[key] = record
                temporary = cache.with_suffix(".tmp")
                temporary.write_text(json.dumps(values), encoding="utf-8")
                replace_retry(temporary, cache)
        from style_condition.encoders import weights_fingerprint
        receipt = dict(metric=args.metric, torch=torch.__version__, cpu=True, rows=len(rows),
                       current_keys=len(values), serial_fallback=args.serial, pid=os.getpid(),
                       scorer_sha256=panel.sha(root / "a6work/clip_csd_a6.py"),
                       weights={k: weights_fingerprint(k) for k in ("clip_b32", "csd")})
        cache.with_suffix(".receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
        return
    if args.metric == "ms_ssim_rgb":
        import torch
        import pyiqa
        from PIL import Image
        import numpy as np

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.backends.mkldnn.enabled = not args.serial
        torch.hub.set_dir(str(args.hub))
        model = pyiqa.create_metric("ms_ssim", device="cpu", test_y_channel=False)

        def rgb(path):
            with Image.open(path) as im:
                arr = np.array(im.convert("RGB"))
            return torch.from_numpy(arr).permute(2, 0, 1)[None].float() / 255

        cache = args.cache / "ms_ssim_rgb.json"
        values = json.loads(cache.read_bytes()) if cache.exists() else {}
        with torch.inference_mode():
            for row in rows:
                key = row["image_sha256"] + "/" + row["reference_sha256"]
                if key not in values:
                    value = model(rgb(row["image"]), rgb(row["reference"])).item()
                    values[key] = {"ms_ssim_rgb": value}
                    temporary = cache.with_suffix(".tmp")
                    temporary.write_text(json.dumps(values), encoding="utf-8")
                    replace_retry(temporary, cache)
        receipt = dict(metric=args.metric, torch=torch.__version__, pyiqa=pyiqa.__version__,
                       cpu=True, rows=len(rows), current_keys=len(values), weights={},
                       serial_fallback=args.serial, pid=os.getpid())
        cache.with_suffix(".receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
        return
    path = args.cache / (args.metric + ".json")
    panel.worker(SimpleNamespace(metric=args.metric, hub=args.hub, serial=args.serial), rows, path)
    receipt = path.with_suffix(".receipt.json")
    data = json.loads(receipt.read_bytes())
    data.update(pid=os.getpid(), stage0_implementation=False)
    receipt.write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()







