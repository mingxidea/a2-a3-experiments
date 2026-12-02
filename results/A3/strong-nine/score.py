"""Score original-resolution returned PNGs; each metric runs in its own process."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")
from PIL import Image
from experiments.codec_demo.evaluate import pixels, scorer

def paths():
    selection = json.loads((HERE/"selection.json").read_bytes())
    selection["kodim23"] = ["Pixel"]
    for source, styles in selection.items():
        run = HERE.parent/"minimal-demo" if source == "kodim23" else HERE
        original = ROOT/f"experiments/kodak_style_routes/full24/input/sources/{source}.png"
        for style in styles:
            for bits in (8, 4, 3):
                path = ROOT/f"results/A2/outputs/{source}/{style}.png" if bits == 8 else run/f"out/{source}-Q{bits}/{style}.png"
                if path.is_file():
                    receipt = json.loads(path.with_suffix(".json").read_bytes())
                    sha = hashlib.sha256(path.read_bytes()).hexdigest()
                    assert sha == receipt["output_sha256"] and receipt["style_id"] == style
                    yield source, style, bits, path, original, sha


def build(metric):
    if metric in ("liqe","qrealign","qualiclip"):
        calc = scorer(metric)
        return lambda p,r,s: {metric: float(calc(p)[metric])}
    if metric == "fr":
        return lambda p,r,s: pixels(dict(image=p,reference=r,group="A3"))
    if metric == "lpips":
        import torch
        import lpips
        from experiments.codec_demo.fr_supplement import tensor, checked_digest
        hub = Path("M:/风格建模备份-20261119-1639/work/a2-codec-deps/torch/hub")
        torch.hub.set_dir(str(hub))
        checked_digest(hub/"checkpoints/alexnet-owt-7be5be79.pth","7be5be79")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = lpips.LPIPS(net="alex",version="0.1").eval().to(device)
        @torch.inference_mode()
        def perceptual(p,r,s):
            return {"lpips":model(tensor(p,device),tensor(r,device),normalize=True).item()}
        return perceptual
    if metric == "csd":
        from experiments.codec_demo.edition_style_eval import similarity_scorer,target_result
        calc = similarity_scorer()
        def style_score(p,r,s):
            csd,rank,_ = target_result(calc([p])[0],s)
            return dict(csd=csd, target_rank=rank)
        return style_score
    if metric == "clip":
        import torch
        from style_condition.encoders import load_encoder
        encoder = load_encoder("clip_b32","cuda" if torch.cuda.is_available() else "cpu")
        def content(p,r,s):
            with Image.open(p) as im, Image.open(r) as ref:
                a,b = encoder([im,ref])
            return {"clip_i":float(a@b)}
        return content
    raise ValueError(metric)


def main(metric):
    cache = HERE/"scores"/f"{metric}.json"
    cache.parent.mkdir(exist_ok=True)
    values = json.loads(cache.read_bytes()) if cache.exists() else {}
    calc = None
    for src,style,bits,p,r,sha in paths():
        key = f"{src}/{style}/{sha}"
        if key in values:
            continue
        calc = calc or build(metric)
        values[key] = calc(p,r,style)
        assert all(math.isfinite(v) for v in values[key].values())
        tmp = cache.with_suffix(".tmp")
        tmp.write_text(json.dumps(values, indent=2))
        tmp.replace(cache)
    print(metric, len(values), flush=True)

if __name__ == "__main__":
    main(sys.argv[1])
