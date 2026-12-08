"""Score every extension using the archived metric workers with verified weights."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--repo", type=Path,required=True)
p.add_argument("--manifests", nargs="+",type=Path,required=True)
a = p.parse_args()
repo = a.repo.resolve()
def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def dump(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
rows = [r for path in a.manifests for r in read(path)]
inv = []
for row in rows:
    assert sha(OUT/row["stream"]) == row["bitstream_sha256"]
    assert (OUT/row["stream"]).stat().st_size*8/393216 == float(row["bpp"])
    inv.append(dict(image=str(OUT/row["image"]), reference=str(repo/row["reference"]),
                    sha256=row["sha256"],reference_sha256=row["reference_sha256"],style=""))
snapshot = OUT/"extension_score_input.json"
snapshot.write_text(json.dumps(inv,ensure_ascii=False),encoding="utf-8")
env=dict(os.environ, HF_HUB_OFFLINE="1",USE_TF="0",
    PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
vendor=[Path.home()/"AppData/Local/Temp/a3-score-packages",repo/"work/kodak-nr/liqe/vendor",repo/"work/topiq/vendor"]
env["PYTHONPATH"] = os.pathsep.join(str(x) for x in vendor if x.is_dir()) + os.pathsep + env.get("PYTHONPATH","")
metrics=("lpips","topiq_nr","liqe")
pids=set()
for metric in metrics:
    scorer=repo/"results/A3/rd-k32768/score.py"
    command=[sys.executable,"-B","-X","faulthandler","-c","import sys,runpy,torch; assert torch.cuda.is_available(); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')",str(scorer),"--worker",metric,"--input",str(snapshot),"--workspace",str(OUT/"extension_gpu_scoring")]
    with (OUT/f"extension_{metric}.log").open("w",encoding="utf-8") as log:
        subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    cached=OUT/"extension_gpu_scoring/scores"
    rec=json.loads((cached/(metric+".receipt.json")).read_bytes())
    old=json.loads((repo/("results/A2-codec-demo/baselines-resampled-kodak24/score-receipts/"+metric+".receipt.json")).read_bytes())
    assert rec["protocol"]==old["protocol"] and rec["missing"]==0 and rec["inventory_sha256"]==sha(snapshot)
    assert sorted(rec["weights_sha256"].values())==sorted(old["weights_sha256"].values())
    pids.add(rec["pid"])
    vals=json.loads((cached/(metric+".current.json")).read_bytes())
    for row,scores in zip(rows,vals,strict=True):
        row.update(scores)
    print(metric,rec["pid"],rec["scored"],flush=True)
assert len(pids)==len(metrics)
dump(OUT/"extension_scored.csv",rows)
