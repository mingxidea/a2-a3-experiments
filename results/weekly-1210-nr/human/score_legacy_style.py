"""Apply the frozen NR checkpoint to old human ratings whose requested head exists."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from types import ModuleType

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
LEGACY = ROOT/"results/omni22/human-review-20261120/2521f3b1baa3"
R03 = ROOT/"work/a6-fr-r03/input/results/A4/phase1-topiq-r03"
WORK = ROOT/"work/weekly-1210-nr/legacy-style"
SHA = "ed434f0fe1d28ed260f9eedb78c5a23e0184b2996571430fedb179a98d9e431b"


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",USE_TF="0")
    sys.path[:0] = [str(R03),str(ROOT)]
    sys.modules.setdefault("fcntl",ModuleType("fcntl"))
    import predict_style_r03 as frozen
    from prepare_inputs import MAIN
    WORK.mkdir(exist_ok=True,parents=True)
    humans = read(LEGACY/"preferences.csv")
    votes = {r["task_id"]:r for r in read(LEGACY/"ratings-original.csv") if r["kind"]=="preference"}
    index = {r["target_sha256"]:r for r in read(ROOT/"results/style-modeling-data/dataset/omni/image-index.csv")}
    selected = [r for r in humans if r["style"] in MAIN]
    assert len(humans)==79 and len(selected)==40 and len({r["style"] for r in selected})==5
    assert len({(r["image_sha256"],r["style"]) for r in selected})==40
    for r in selected:
        assert votes[r["task_id"]]["reviewer_type"]=="human"
        assert float(votes[r["task_id"]]["score"])==float(r["human_score"])
        assert index[r["image_sha256"]]["training_split"]==r["split"]=="dev"
        assert hashlib.sha256((ROOT/r["image"]).read_bytes()).hexdigest()==r["image_sha256"]
    inventory = WORK/"input.csv"
    write(inventory,[dict(id=r["task_id"],image=r["image"],image_sha256=r["image_sha256"],target_style=r["style"])
                     for r in selected])
    output = WORK/"predictions.csv"
    checkpoint = R03/"phase13/runs/nr-256-main10-narrow-s20261120/best.pt"
    args = frozen.arguments(["--repo",str(ROOT),"--checkpoint",str(checkpoint),"--checkpoint-sha256",SHA,
                             "--input",str(inventory),"--asset-root",str(ROOT),"--output",str(output),
                             "--device","cpu","--threads","1","--batch-size","2","--overwrite"])
    receipt = frozen.run(args)
    predictions = {r["id"]:r for r in read(output)}
    lines = []
    for r in selected:
        p = predictions[r["task_id"]]
        assert p["image_sha256"]==r["image_sha256"] and p["target_style"]==r["style"]
        lines.append(dict(task_id=r["task_id"],sha256=r["image_sha256"],style=r["style"],group=r["group"],
                          split=r["split"],human=r["human_score"],r03=p["target_style_score"],
                          teacher=r["original_simulated_score"],legacy_topiq=r["topiq"]))
    write(OUT/"legacy-style-r03.csv",lines)
    (OUT/"legacy-style-r03-receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
