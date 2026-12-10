"""Use the frozen PyIQA functions in isolation from unused vendor backends."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

def load_functions(path, names, scope):
    module = ast.parse(path.read_text(encoding="utf-8"))
    functions = {node.name: node for node in module.body
                 if isinstance(node, ast.FunctionDef)}
    selected = ast.Module(body=[functions[name] for name in names], type_ignores=[])
    exec(compile(selected, str(path), "exec"), scope)

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.backends.mkldnn.enabled = False
vendor = Path("work/kodak-nr/liqe/vendor/pyiqa")
scope = {"np": np, "torch": torch, "F": F, "to_2tuple": lambda x: (x, x)}
sources = {
    "utils/color_util.py": ("rgb2yiq", "to_y_channel"),
    "matlab_utils/functions.py": ("fspecial", "filter2"),
    "archs/func_util.py": ("preprocess_rgb",),
    "archs/ssim_arch.py": ("ssim", "ms_ssim"),
    "archs/../default_model_configs.py": (),
}
for file, names in sources.items():
    load_functions(vendor / file, names, scope)

def tensor(path):
    with Image.open(path) as image:
        rgb = np.array(image.convert("RGB"))
    arr = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255
    return scope["preprocess_rgb"](arr, True, 255, "yiq").to(torch.float64)

def key(row):
    return row["image_sha256"] + "/" + row["reference_sha256"]

def write(path, content):
    temp = path.with_suffix(".isolated-tmp")
    temp.write_text(json.dumps(content, indent=2), encoding="utf-8")
    temp.replace(path)

path = Path("work/weekly-1210-codecs/scores/lalic/ms_ssim.json")
scorer = Path("results/A3/rd-k32768/score.py")
records = json.loads(path.read_bytes())
with Path("results/weekly-1210-codecs/lalic/all-settings.csv").open(encoding="utf-8-sig", newline="") as stream:
    rows = list(csv.DictReader(stream))
already = [row for row in rows if key(row) in records]
checks = already[::max(1, len(already) // 8)]
assert len(checks) >= 8
errors = []
with torch.inference_mode():
    for row in checks + [row for row in rows if key(row) not in records]:
        value = scope["ms_ssim"](tensor(row["image"]), tensor(row["reference"]), data_range=255).item()
        if key(row) in records:
            error = abs(value - records[key(row)]["ms_ssim"])
            assert error < 1e-9, (error, row["source"], row["setting"])
            errors.append(error)
        else:
            records[key(row)] = {"ms_ssim": value}
            write(path, records)

write(path.with_suffix(".receipt.json"),
      {"metric": "ms_ssim", "cpu": True, "torch": torch.__version__,
       "scorer_sha256": hashlib.sha256(scorer.read_bytes()).hexdigest(),
       "weights": {}, "rows": len(rows), "current_keys": len({key(row) for row in rows}),
       "serial_fallback": True, "isolated_frozen_pyiqa_functions": True,
       "paired_backend_checks": len(errors), "max_absolute_difference": max(errors),
       "vendor_sha256": {file: hashlib.sha256((vendor / file).read_bytes()).hexdigest()
                         for file in sources}})
