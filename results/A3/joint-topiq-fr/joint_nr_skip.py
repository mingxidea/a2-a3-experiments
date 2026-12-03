"""Predeclared NR skip-connection experiment after all three v2 branches fail dev."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import joint_data as jd
import style_topiq as st
import train_joint as j

HERE = jd.HERE
MIXES = (.05, .10, .15, .20, .25, .30, .35, .40)
NAME = "v2-joint-with-frozen-nr-style-skip"


def branch_config(name):
    return ("official" if "official" in name else "transfer-nr"),("layer4" in name)


def make_nr():
    base,head=st.restore("nr",st.load_frozen()["models"]["nr"])
    return st.Capture(base.to(st.DEVICE).eval()),head


@torch.no_grad()
def nr_scores(target, backbone=None):
    cap,head=make_nr() if backbone is None else backbone
    parts=[]
    for batch in target.split(8):
        tokens, pooled, _=cap.run(j.to_image(batch))
        parts.append(head(tokens.half().float() if head.arch=="attention" else pooled).cpu())
    if backbone is None:
        cap.remove()
    return torch.cat(parts).numpy()


def branch_prediction(name, source, x, wrong):
    init,layer4=branch_config(name)
    state=torch.load(source/f"{name}.pt",map_location="cpu",weights_only=True)
    model=j.restore(init,layer4,state)
    return j.predict(model,x,wrong)[:,:,:10]


def blend(fr,nr,weight):
    return fr*(1-weight)+nr[None,:,:]*weight


def evaluate_test(freeze,source):
    receipt=HERE/"joint_fr_test_receipt.json"
    with receipt.open("x",encoding="utf-8") as stream:
        json.dump(dict(status="started",freeze_sha256=st.sha(HERE/"joint_fr_frozen.json"),
                       test_opened_after_freeze=True),stream)
    for path,digest in freeze["inputs"].items():
        assert st.sha(st.ROOT/path)==digest
    weights={p.name:st.sha(p) for p in source.glob("*.pt")}
    assert weights==freeze["original_checkpoints_sha256"]
    rows=jd.dataset(("test",))["test"]
    calibration=json.loads((HERE/"content_calibration.json").read_bytes())
    dino=jd.DINO()
    _,data=jd.prepare_split(dino,rows,"test",calibration,6)
    jd.audit_pairs(data,calibration,"test")
    from extend_tier_c import extend
    tier=extend(dino,rows,HERE/"test_pairs.csv",calibration)
    st.dump_json(HERE/"tier_c_test.json",tier)
    del dino,data
    torch.cuda.empty_cache()
    _,pairs=j.load_inputs("test")
    x=j.preload(rows,pairs)
    s,c=j.values(rows,pairs)
    wrong=torch.tensor(jd.paired(rows,12))
    p=j.old_baselines(x,wrong,c)
    for name in freeze["original_branches"]:
        p[name]=branch_prediction(name,source,x,wrong)
    scores=nr_scores(x[0])
    p[NAME]=blend(p[freeze["source_branch"]],scores,freeze["skip_weight"])
    report=freeze["development_report"].copy()
    diagnostic=st.csv_rows(HERE/"joint_fr_reference_diagnostic.csv")
    output=[]
    for name,v in p.items():
        report.append(dict(split="test",branch=name,**j.gates(v,s,c)))
        diagnostic.extend(j.details("test",name,v,s,c))
    for i,row in enumerate(rows):
        for k,t in enumerate(j.TIERS):
            r=dict(id=row["id"],group=row["group"],tier=t,content=float(c[k,i]))
            for idx,style in enumerate(st.STYLES):
                r[f"pure_{style}"]=float(s[i,idx])
                r[f"joint_{style}"]=float(jd.label_joint(s[i,idx],c[k,i]))
                for name,pred in p.items():
                    r[f"{name}_{style}"]=float(pred[k,i,idx])
            output.append(r)
    st.dump_csv(HERE/"joint_fr_test_predictions.csv",output)
    st.dump_csv(HERE/"joint_fr_reference_diagnostic.csv",diagnostic)
    j.write_report(report,True)
    gates=j.gates(p[NAME],s,c)
    st.dump_json(receipt,dict(status="complete",test_opened_after_freeze=True,targets=len(rows),pairs=len(output),
                    freeze_sha256=st.sha(HERE/"joint_fr_frozen.json"),test_gates=gates,
                    predictions_sha256=st.sha(HERE/"joint_fr_test_predictions.csv"),
                    pairs_sha256=st.sha(HERE/"test_pairs.csv")))


def train_skip(args):
    prior_path=HERE/"joint_fr_test_receipt.json"
    original_receipt=json.loads(prior_path.read_bytes())
    assert original_receipt["status"]=="sealed_dev_gate_failed" and original_receipt["test_opened"] is False
    assert not (HERE/"joint_fr_frozen.json").exists()
    table=st.csv_rows(HERE/"joint_fr_training_report.csv")
    names={p.stem for p in args.source.glob("*.pt")}
    candidates=[r for r in table if r["branch"] in names]
    assert len(candidates)==3 and all(r["all_pass"]=="False" for r in candidates)
    best=max(candidates,key=lambda r:(float(r["matched_srcc"]),float(r["mixed_srcc"]),r["branch"]))
    branch=best["branch"]
    rows,pairs=j.load_inputs("dev")
    x=j.preload(rows,pairs)
    s,c=j.values(rows,pairs)
    wrong=torch.tensor(jd.paired(rows,12))
    # The base used here is reconstructed from the saved FP16 trainable parameters.
    f=branch_prediction(branch,args.source,x,wrong)
    n=nr_scores(x[0])
    labels=jd.label_joint(s,c[0,:,None])
    print("matched joint label vs pure label",j.srcc(labels,s),flush=True)
    grid=[]
    for w in MIXES:
        result=j.gates(blend(f,n,w),s,c)
        grid.append(dict(skip_weight=w,**result))
        print(json.dumps(grid[-1]),flush=True)
    st.dump_csv(HERE/"joint_fr_nr_skip_grid.csv",grid)
    chosen=max(grid,key=lambda r:(r["all_pass"],r["matched_srcc"],r["mixed_srcc"],-r["skip_weight"]))
    trace=list(table)
    trace.append(dict(split="dev",branch=NAME,epoch=best["epoch"],**chosen))
    j.write_report(trace,False)
    diagnostic=st.csv_rows(HERE/"joint_fr_reference_diagnostic.csv")
    diagnostic+=j.details("dev",NAME,blend(f,n,chosen["skip_weight"]),s,c)
    st.dump_csv(HERE/"joint_fr_reference_diagnostic.csv",diagnostic)
    if not chosen["all_pass"]:
        st.dump_json(prior_path,dict(**original_receipt,skip_branch_all_pass=False))
        return
    final=HERE/"joint_fr_fp16.pt"
    final.write_bytes((args.source/f"{branch}.pt").read_bytes())
    check=branch_prediction(branch,args.source,x,wrong)
    confirmed=j.gates(blend(check,n,chosen["skip_weight"]),s,c)
    assert confirmed["all_pass"]
    snapshot=HERE/"joint_fr_predefined_test_receipt.json"
    prior_path.replace(snapshot)
    tracked=[*j.frozen_paths(),Path(__file__)]
    init,layer4=branch_config(branch)
    data=dict(action="frozen_after_dev_pass",name=NAME,source_branch=branch,init=init,layer4=layer4,
              skip_grid=MIXES,skip_weight=chosen["skip_weight"],checkpoint_sha256=st.sha(final),
              original_branches=sorted(names),original_checkpoints_sha256={p.name:st.sha(p) for p in args.source.glob("*.pt")},
              branches=trace,development_report=trace,test_opened=False,dev_gates=confirmed,
              inputs={p.relative_to(st.ROOT).as_posix():st.sha(p) for p in tracked})
    st.dump_json(HERE/"joint_fr_frozen.json",data)
    evaluate_test(data,args.source)


def predict(args):
    frozen=json.loads((HERE/"joint_fr_frozen.json").read_bytes())
    assert frozen["name"]==NAME
    receipt=json.loads((HERE/"joint_fr_test_receipt.json").read_bytes())
    assert receipt["status"]=="complete" and receipt["test_gates"]["all_pass"]
    assert receipt["freeze_sha256"]==st.sha(HERE/"joint_fr_frozen.json")
    for path,digest in frozen["inputs"].items():
        assert st.sha(st.ROOT/path)==digest
    weight=HERE/"joint_fr_fp16.pt"
    assert st.sha(weight)==frozen["checkpoint_sha256"]
    model=j.restore(frozen["init"],frozen["layer4"],torch.load(weight,map_location="cpu",weights_only=True)).eval()
    rows=st.csv_rows(args.input) if args.input.suffix.lower()==".csv" else json.loads(args.input.read_bytes())
    nr_backbone=make_nr()
    with torch.inference_mode():
        for start in range(0,len(rows),8):
            part=rows[start:start+8]
            a=[]; b=[]
            for r in part:
                for field,dest in (("image",a),("reference",b)):
                    path=st.ROOT/r[field]
                    sha=st.sha(path)
                    expected=r.get(f"{field}_sha256") or (r.get("sha256") if field=="image" else None)
                    assert not expected or sha==expected
                    r[f"joint_fr_{field}_sha256"]=sha
                    dest.append(j.pixels(jd.read_image(path)))
            a,b=torch.stack(a),torch.stack(b)
            logits=model(j.to_image(a),j.to_image(b))[0].cpu().numpy()
            v=blend(logits[None,:,:10],nr_scores(a,nr_backbone),frozen["skip_weight"])[0]
            for r,p,q in zip(part,v,logits,strict=True):
                for style,value in zip(st.STYLES,p,strict=True):
                    r[f"style_topiq_fr_v2__{style}"]=float(value)
                r["style_topiq_fr_v2"]=r[f"style_topiq_fr_v2__{r['style']}"]
                r["style_topiq_fr_v2_content"]=float(q[10])
    nr_backbone[0].remove()
    st.dump_csv(args.predictions,rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path)
    p.add_argument("--input",type=Path)
    p.add_argument("--predictions",type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.input:
        predict(args)
    else:
        train_skip(args)
