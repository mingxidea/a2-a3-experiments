"""Exercise the new collect entry point on frozen inputs in an isolated CPU scratch directory."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec); spec.loader.exec_module(value);return value

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("candidate",type=Path)
    parser.add_argument("--work",type=Path,default=Path("/root/a6/work"))
    args=parser.parse_args()
    work=args.work;phase="ultralow"
    plan=work/phase/"prepared.json"
    before=sha256(plan.read_bytes()).hexdigest()
    candidate=module("a6_candidate",args.candidate)
    codec=module("a6_codec","/root/a6/codec_a3r4.py");codec.initialize()
    sys.path.insert(0,"/root/repo/results/A3/rd-k32768")
    previous=module("a6_previous","/root/repo/results/A3/new10-pipeline/render_new10.py")
    with TemporaryDirectory(prefix="a6-collect-regression-") as tmp:
        scratch=Path(tmp);(scratch/phase).mkdir()
        (scratch/"fit").symlink_to(work/"fit",target_is_directory=True)
        for sub in ["out","streams","receiver-32768-768x512","receiver-32768-512x768"]:
            (scratch/phase/sub).symlink_to(work/phase/sub,target_is_directory=True)
        frozen=json.loads(plan.read_bytes())
        (scratch/phase/"prepared.json").write_bytes(plan.read_bytes())
        candidate.WORK=previous.ROOT=scratch
        candidate.STATE["a3r4"]=codec
        driver=SimpleNamespace(previous=previous)
        # Supply a private copy to test all 960 metadata records while rendering continues elsewhere.
        candidate.collect(driver,phase,finish=False,prepared=frozen)
        expected={}
        for row in frozen:
            key=row["key"]
            if key not in expected:
                raw=(work/"fit"/key/"content.bin").read_bytes()
                expected[key]=int.from_bytes(raw[17:18],"little",signed=True)
            assert row["offset"]==expected[key],(key,row["offset"],expected[key])
        current=json.loads((scratch/phase/"rows.json").read_bytes())
        assert current
        # Capture a stable already-rendered subset for the default finish=True entry.
        subset=[r for r in json.loads(plan.read_bytes()) if r["source"] in {"kodim03","kodim13","kodim23"}]
        assert len(subset)==120
        (scratch/phase/"prepared.json").write_text(json.dumps(subset),encoding="utf-8")
        previous.collect(phase,finish=True)
        prior=json.loads((scratch/phase/"rows.json").read_bytes())
        candidate.collect(driver,phase)
        result=json.loads((scratch/phase/"rows.json").read_bytes())
        assert len(result)==len(prior)==120
        changes=0
        for old,new in zip(prior,result,strict=True):
            assert new["offset"]==expected[new["key"]]
            assert {k:v for k,v in old.items() if k!="offset"}=={k:v for k,v in new.items() if k!="offset"}
            changes+=old["offset"]!=new["offset"]
        assert changes==90
        preserved=sha256((scratch/phase/"rows.json").read_bytes()).hexdigest()
        decoy=[dict(subset[0],content_frame_sha256="0"*64)]
        try: candidate.collect(driver,phase,finish=False,prepared=decoy)
        except ValueError as exc: assert "SHA-256" in str(exc)
        else:raise AssertionError("Wrong frame digest accepted")
        assert preserved==sha256((scratch/phase/"rows.json").read_bytes()).hexdigest()
        assert before==sha256(plan.read_bytes()).hexdigest()
        print(json.dumps(dict(status="pass",metadata_rows=len(frozen),unique_packets=len(expected),partial_rows=len(current),
               pilot_rows=len(prior),pilot_corrected_rows=changes,pilot_other_fields_identical=True,
               wrong_frame_digest_rejected=True,failed_update_preserved_old_rows=True,prepared_sha256=before,
               candidate_sha256=sha256(args.candidate.read_bytes()).hexdigest())))
if __name__=="__main__":main()

