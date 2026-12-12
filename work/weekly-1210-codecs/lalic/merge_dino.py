import csv
import json
from pathlib import Path

out = Path("results/weekly-1210-codecs/lalic")
work = Path("work/weekly-1210-codecs/scores/lalic")
with (out / "all-settings.csv").open(encoding="utf-8-sig", newline="") as stream:
    manifest = list(csv.DictReader(stream))
keys = {row["image_sha256"] + "/" + row["reference_sha256"] for row in manifest}
dino_path = work / "dino.json"
dino = json.loads(dino_path.read_bytes())
extension_dir = work.parent / "lalic-q2"
extension = json.loads((extension_dir / "dino.json").read_bytes())
receipts = [json.loads((folder / "dino.receipt.json").read_bytes())
            for folder in (work, extension_dir)]
for field in ("cpu", "torch", "scorer_sha256", "weights"):
    assert receipts[0][field] == receipts[1][field]
assert all(dino[key] == extension[key] for key in dino.keys() & extension.keys())
dino.update(extension)
assert keys <= dino.keys()
temp = dino_path.with_suffix(".merge")
temp.write_text(json.dumps(dino), encoding="utf-8")
temp.replace(dino_path)

