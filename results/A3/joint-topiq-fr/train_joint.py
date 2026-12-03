"""Fit and evaluate the joint content/style CFANet with a sealed test gate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

import joint_data as jd
import style_topiq as st
import style_topiq_diagnostics as v1

HERE = jd.HERE
MODES = (("transfer-nr",False),("official",False),("transfer-nr",True))
TIERS = ("matched","mismatched","degraded")
LIMITS = dict(matched_srcc=.72,mixed_srcc=.80,drop=.20,win=.90,style_srcc=.65)
DEVICE = st.DEVICE


def frozen_paths():
    base=st.HERE
    yield from (HERE / name for name in ("joint_data.py","train_joint.py","extend_tier_c.py","tier_c_extension.json","content_calibration.json","dev_pairs.csv","train_pairs.csv"))
    yield from (base / name for name in ("style_topiq.py","style_topiq_diagnostics.py","style_topiq_frozen.json","style_topiq_fr.pt","style_topiq_nr.pt"))
    yield st.FR_WEIGHTS
    yield st.NR_WEIGHTS


def load_inputs(split, data=None):
    rows=jd.dataset((split,))[split]
    if data is None:
        indexed={r["id"]:r for r in st.csv_rows(HERE / f"{split}_pairs.csv")}
        pairs=[indexed[r["id"]] for r in rows]
        shifts=jd.paired(rows,12)
        for r,p,i in zip(rows,pairs,shifts,strict=True):
            assert r["target_sha256"]==p["target_sha256"] and r["reference_sha256"]==p["matched_ref_sha256"]
            assert rows[i]["id"]==p["mismatched_ref_id"] and rows[i]["reference_sha256"]==p["mismatched_ref_sha256"]
    else:
        pairs=data
    return rows,pairs


def pixels(im):
    im=im.resize((st.SIZE,st.SIZE),jd.BICUBIC)
    return torch.from_numpy(np.array(im,copy=True)).permute(2,0,1)


def preload(rows,pairs):
    def read(pair):
        r,p=pair
        target=pixels(jd.read_image(st.ROOT/r["target_path"]))
        reference=jd.read_image(st.ROOT/r["reference_path"])
        degraded=jd.distortion(reference,r,int(p["variant"]))
        return target,pixels(reference),pixels(degraded)

    with ThreadPoolExecutor(max_workers=4) as workers:
        result=list(workers.map(read,zip(rows,pairs,strict=True)))
    print("preloaded paired triplets",len(result),flush=True)
    return tuple(torch.stack(x) for x in zip(*result,strict=True))


def to_image(x):
    return x.to(DEVICE,non_blocking=True).float()/255.


class Model(nn.Module):
    """The official attention path with one shared representation and three output groups."""
    def __init__(self, init, layer4):
        super().__init__()
        self.net=st.make_network("fr",init)
        self.net.score_linear=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128),nn.GELU(),
                                            nn.Dropout(.1),nn.Linear(128,21))
        self.net.semantic_model.requires_grad_(False)
        if layer4:
            self.net.semantic_model.layer4.requires_grad_(True)
        for part in self.net.modules():
            if isinstance(part,nn.modules.batchnorm._BatchNorm):
                part.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.net.semantic_model.eval()
        for part in self.net.modules():
            if isinstance(part,nn.modules.batchnorm._BatchNorm):
                part.eval()
        return self

    def beam(self, a,b,pool,project,attention,position,spatial):
        diff=self.net.dist_func(a,b)
        sample=torch.cat([a,b,diff],dim=1) * pool(diff)
        if sample.shape[2]>spatial[0] and sample.shape[3]>spatial[1]:
            sample=F.adaptive_avg_pool2d(sample,spatial)
        pos=F.interpolate(position,size=sample.shape[2:],mode="bicubic",align_corners=False)
        token=project(sample).flatten(2).permute(2,0,1)+pos.flatten(2).permute(2,0,1)
        return attention(token)

    def forward(self,target,reference):
        n=target.shape[0]
        k=reference.shape[0]//n
        dst=self.net.semantic_model(self.net.preprocess(target))
        ref=self.net.semantic_model(self.net.preprocess(reference))
        pos=torch.cat((self.net.h_emb.expand(-1,-1,-1,self.net.w_emb.shape[-1]),
                       self.net.w_emb.expand(-1,-1,self.net.h_emb.shape[-2],-1)),dim=1)
        spatial=dst[-1].shape[-2:]
        tokens=[]
        for j in reversed(range(len(dst))):
            a=dst[j].repeat(k,1,1,1)
            b=ref[j]
            def layer(x,y,position,j=j):
                return self.beam(x,y,self.net.weight_pool[j],self.net.dim_reduce[j],
                                 self.net.sa_attn_blks[j],position,spatial)
            tokens.append(checkpoint(layer,a,b,pos,use_reentrant=False) if self.training else layer(a,b,pos))
        query=tokens[0]
        for block,token in zip(self.net.attn_blks,tokens[1:],strict=True):
            query=block(query,token)
        return self.net.score_linear(self.net.attn_pool(query).mean(dim=0)).sigmoid().reshape(k,n,21)


def sl1_plcc(a,b):
    a,b=a.float(),b.float()
    return st.batch_loss(a.flatten(0,1), b.flatten(0,1), "smooth-plcc")


def loss(out,s,c):
    joint,cp,style=out[:,:,:10].float(),out[:,:,10:11].float(),out[:,:,11:].float()
    target=s.unsqueeze(0).expand_as(style)
    y=target.clamp_min(1e-6)**.6 * c.clamp_min(1e-6)**.4
    hinge=(.25-(joint[0]-joint[1])).relu().mean()+.5*(.08-(joint[0]-joint[2])).relu().mean()
    return sl1_plcc(joint,y)+.5*sl1_plcc(cp,c)+.3*sl1_plcc(style,target)+.5*hinge


def srcc(a,b):
    return np.mean([st.spearmanr(a[:,j],b[:,j]).statistic for j in range(a.shape[1])])


def gates(pred, s, c):
    y=jd.label_joint(s[None,:,:],c[:,:,None])
    a,b,d=pred
    delta=a-b
    g=dict(matched_srcc=float(srcc(a,y[0])),mixed_srcc=float(srcc(np.concatenate((a,b)),np.concatenate((y[0],y[1])))),
           drop=float(delta.mean()),win=float((delta>0).mean()),style_srcc=float(srcc(a,s)),
           mean_matched=float(a.mean()),mean_degraded=float(d.mean()),mean_mismatched=float(b.mean()))
    g["tier_order"]=g["mean_matched"]>g["mean_degraded"]>g["mean_mismatched"]
    g["all_pass"]=bool(g["tier_order"] and all(g[k]>=v for k,v in LIMITS.items()))
    return g


def details(split,variant,pred,s,c):
    y=jd.label_joint(s[None,:,:],c[:,:,None])
    out=[]
    for j,name in enumerate(st.STYLES):
        d=pred[0,:,j]-pred[1,:,j]
        out.append(dict(split=split,branch=variant,style=name,n=len(s),
                        mean_matched=float(pred[0,:,j].mean()), mean_mismatched=float(pred[1,:,j].mean()),
                        mean_degraded=float(pred[2,:,j].mean()),drop=float(d.mean()),win=float((d>0).mean()),
                        matched_srcc=float(st.spearmanr(pred[0,:,j],y[0,:,j]).statistic),
                        mixed_srcc=float(st.spearmanr(pred[:2,:,j].reshape(-1),y[:2,:,j].reshape(-1)).statistic),
                        style_srcc=float(st.spearmanr(pred[0,:,j],s[:,j]).statistic)))
    return out


def values(rows,pairs):
    s=np.array([r["scores"] for r in rows],dtype=np.float32)
    c=np.array([[float(r[f"{k}_c"]) for r in pairs] for k in TIERS],dtype=np.float32)
    return s,c


def batched(x, inds, wrong):
    target,ref,degraded=x
    return to_image(target[inds]),to_image(torch.cat((ref[inds],ref[wrong[inds]],degraded[inds])))


@torch.no_grad()
def predict(model,x,wrong,batch=8):
    model.eval()
    out=[]
    for ids in torch.arange(len(x[0])).split(batch):
        out.append(model(*batched(x,ids,wrong)).cpu())
    return torch.cat(out,dim=1).numpy()


@torch.no_grad()
def old_baselines(x,wrong,c):
    spec=st.load_frozen()["models"]
    fr_base,fr_head=st.restore("fr",spec["fr"])
    fr_capture=st.Capture(fr_base.to(DEVICE).eval())
    official=st.make_network("fr","official").to(DEVICE).eval()
    nr_base,nr_head=st.restore("nr",spec["nr"])
    nr_capture=st.Capture(nr_base.to(DEVICE).eval())
    fr,official_out,nr=[],[],[]
    for inds in torch.arange(len(x[0])).split(4):
        a,b=batched(x,inds,wrong)
        expanded=a.repeat(3,1,1,1)
        tokens,pool,_=fr_capture.run((expanded,b))
        fr.append(fr_head(tokens.half().float() if fr_head.arch=="attention" else pool).reshape(3,len(inds),10).cpu())
        official_out.append(official(expanded,b).reshape(3,len(inds),1).cpu())
        tokens,pool,_=nr_capture.run(a)
        nr.append(nr_head(tokens.half().float() if nr_head.arch=="attention" else pool).cpu())
    fr_capture.remove()
    nr_capture.remove()
    return {
        "official-frozen":torch.cat(official_out,dim=1).numpy().repeat(10,axis=2),
        "Style-TOPIQ-FR-v1":torch.cat(fr,dim=1).numpy(),
        "NR-times-DINO":jd.label_joint(torch.cat(nr).numpy()[None,:,:],c[:,:,None]),
    }


def stash(model):
    keys={name for name,p in model.named_parameters() if p.requires_grad}
    return {name:t.detach().cpu().half() for name,t in model.state_dict().items() if name in keys}


def restore(init,layer4,state):
    model=Model(init,layer4)
    missing,extra=model.load_state_dict(state,strict=False)
    assert not extra and set(state)=={n for n,p in model.named_parameters() if p.requires_grad}
    return model.to(DEVICE)


def shifted(rows,epoch):
    valid=[]
    for offset in range(15,len(rows)):
        try:
            pair=jd.paired(rows,offset)
        except AssertionError:
            continue
        valid.append(pair)
    return valid[np.random.default_rng(st.SEED+epoch).integers(len(valid))]


def run_branch(name,init,layer4,x,train_rows,s,c,embedding,vx,wrong_dev,ys,yc,args):
    torch.manual_seed(st.SEED)
    model=Model(init,layer4).to(DEVICE)
    backbone=list(p for p in model.net.semantic_model.parameters() if p.requires_grad)
    backbone_ids={id(p) for p in backbone}
    rest=[p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
    opt=torch.optim.AdamW([dict(params=rest,lr=1e-4),dict(params=backbone,lr=1e-5)],weight_decay=1e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs*((len(s)+args.batch-1)//args.batch))
    calibration=json.loads((HERE/"content_calibration.json").read_bytes())
    gen=torch.Generator().manual_seed(st.SEED)
    progress=[]
    best=None
    for epoch in range(1,args.epochs+1):
        started=time.monotonic()
        wrong=torch.tensor(shifted(train_rows,epoch),dtype=torch.long)
        negative=jd.content((embedding["target"]*embedding["reference"][wrong.numpy()]).sum(axis=1),calibration)
        c_epoch=torch.from_numpy(np.stack([c[0],negative,c[2]])).float()
        model.train()
        total=0.
        permutation=torch.randperm(len(s),generator=gen)
        for step,idx in enumerate(permutation.split(args.batch),1):
            a,b=batched(x,idx,wrong)
            with torch.autocast(DEVICE,enabled=DEVICE=="cuda",dtype=torch.bfloat16):
                out=model(a,b)
            error=loss(out,torch.from_numpy(s[idx.numpy()]).to(DEVICE),c_epoch[:,idx,None].to(DEVICE))
            opt.zero_grad(set_to_none=True)
            error.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step(); schedule.step()
            total+=float(error.detach())*len(idx)
            if step%40==0:
                print(name,epoch,"step",step,"elapsed",round(time.monotonic()-started),flush=True)
        dev=predict(model,vx,wrong_dev,args.batch)
        measures=gates(dev[:,:,:10],ys,yc)
        entry=dict(branch=name,epoch=epoch,train_loss=total/len(s),**measures)
        progress.append(entry)
        print(json.dumps(entry),flush=True)
        ranking=(measures["all_pass"],measures["matched_srcc"],measures["mixed_srcc"])
        if best is None or ranking > best[0]:
            best=(ranking,entry,stash(model))
        st.dump_csv(HERE/f"{name}_trace.csv",progress)
        if best[1]["all_pass"] and epoch>=max(4,min(args.epochs,6)) and epoch-best[1]["epoch"]>=3:
            break
    del model,opt
    model=restore(init,layer4,best[2])
    dev=predict(model,vx,wrong_dev,args.batch)
    return best[1]["epoch"],best[2],dev


def write_report(summary, sealed):
    keys=("split","branch","epoch","matched_srcc","mixed_srcc","drop","win","style_srcc","mean_matched",
          "mean_degraded","mean_mismatched","tier_order","all_pass")
    st.dump_csv(HERE/"joint_fr_training_report.csv",summary)
    lines=["# Style-TOPIQ-FR v2 联合偏好训练","",
           "联合目标使用风格偏好权重 0.6、DINO 内容标定权重 0.4。冻结源划分为 1,529 训练、429 开发，标定仅使用训练集。每轮训练组外错配重新采样，Tier C 使用固定离线配对。","",
           "选模首先检查全部开发门禁。宏平均 SRCC 基于十个画像，错配胜率对 429×10 个成对分数等权。","",
           "| "+" | ".join(keys)+" |","| "+" | ".join(["---"]*len(keys))+" |"]
    for r in summary:
        lines.append("| "+" | ".join(f"{r[k]:.4f}" if isinstance(r.get(k),float) else str(r.get(k,"")) for k in keys)+" |")
    lines.extend(["","封存测试已打开。" if sealed else "封存测试保持关闭。"])
    (HERE/"joint_fr_training_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def train(args):
    if not (HERE/"tier_c_extension.json").is_file():
        raise RuntimeError("Run the deterministic Tier-C extension before training")
    args.output.mkdir(parents=True,exist_ok=True)
    receipts=json.loads((HERE/"pair_receipt.json").read_bytes())
    for key,name in (("train_sha256","train_pairs.csv"),("dev_sha256","dev_pairs.csv"),("calibration_sha256","content_calibration.json")):
        assert receipts[key]==st.sha(HERE/name)
    tr,train_pairs=load_inputs("train")
    dr,dev_pairs=load_inputs("dev")
    tx=preload(tr,train_pairs); dx=preload(dr,dev_pairs)
    s,c=values(tr,train_pairs); ys,yc=values(dr,dev_pairs)
    wrong=torch.tensor(jd.paired(dr,12))
    embeddings=np.load(HERE/"train_dino_features.npz")
    embedding={k:embeddings[k].astype(np.float32) for k in embeddings.files}
    trace=[]; diagnostic=[]
    for name,p in old_baselines(dx,wrong,yc).items():
        m=gates(p,ys,yc)
        trace.append(dict(split="dev",branch=name,**m)); diagnostic.extend(details("dev",name,p,ys,yc))
    write_report(trace,False)
    winners=[]
    for init,layer4 in MODES:
        name="fr-"+init+("-layer4" if layer4 else "")+"-attention-joint"
        epoch,state,out=run_branch(name,init,layer4,tx,tr,s,c,embedding,dx,wrong,ys,yc,args)
        result=gates(out[:,:,:10],ys,yc)
        trace.append(dict(split="dev",branch=name,epoch=epoch,**result))
        diagnostic.extend(details("dev",name,out[:,:,:10],ys,yc))
        if result["all_pass"]:
            winners.append((result["matched_srcc"],result["mixed_srcc"],name))
        torch.save(state,args.output/f"{name}.pt")
        write_report(trace,False)
        st.dump_csv(HERE/"joint_fr_reference_diagnostic.csv",diagnostic)
    if not winners:
        st.dump_json(HERE/"joint_fr_test_receipt.json",dict(status="sealed_dev_gate_failed",test_opened=False))
        return
    _,_,name=max(winners)
    source=args.output/f"{name}.pt"
    target=HERE/"joint_fr_fp16.pt"
    target.write_bytes(source.read_bytes())
    st.dump_json(HERE/"joint_fr_frozen.json",dict(
        action="frozen_after_dev_pass",name=name,init="official" if "official" in name else "transfer-nr",
        layer4="layer4" in name,epoch=next(r["epoch"] for r in trace if r["branch"]==name),
        checkpoint_sha256=st.sha(target),test_opened=False, limits=LIMITS,branches=[r for r in trace],
        inputs={p.relative_to(st.ROOT).as_posix():st.sha(p) for p in frozen_paths()}))


def evaluate_sealed(args):
    freeze_path=HERE/"joint_fr_frozen.json"
    frozen=json.loads(freeze_path.read_bytes())
    assert frozen["action"]=="frozen_after_dev_pass"
    assert any(r["branch"]==frozen["name"] and r["all_pass"] for r in frozen["branches"])
    for path,digest in frozen["inputs"].items():
        assert st.sha(st.ROOT/path)==digest
    receipt=HERE/"joint_fr_test_receipt.json"
    with receipt.open("x",encoding="utf-8") as stream:
        json.dump(dict(status="started",freeze_sha256=st.sha(freeze_path),test_opened_after_freeze=True),stream)
    rows=jd.dataset(("test",))["test"]
    calibration=json.loads((HERE/"content_calibration.json").read_bytes())
    dino=jd.DINO()
    _,data=jd.prepare_split(dino,rows,"test",calibration,6)
    jd.audit_pairs(data,calibration,"test")
    from extend_tier_c import extend
    tier_c = extend(dino,rows,HERE/"test_pairs.csv",calibration)
    st.dump_json(HERE/"tier_c_test.json",tier_c)
    del dino,data
    torch.cuda.empty_cache()
    _,pairs=load_inputs("test")
    x=preload(rows,pairs)
    s,c=values(rows,pairs)
    wrong=torch.tensor(jd.paired(rows,12))
    variants={k:dict(joint=v) for k,v in old_baselines(x,wrong,c).items()}
    for init,layer4 in MODES:
        name="fr-"+init+("-layer4" if layer4 else "")+"-attention-joint"
        state=torch.load(args.output/f"{name}.pt",map_location="cpu",weights_only=True)
        model=restore(init,layer4,state)
        out=predict(model,x,wrong,args.batch)
        variants[name]=dict(joint=out[:,:,:10],content=out[:,:,10],style=out[:,:,11:])
        del model,state
    detail=st.csv_rows(HERE/"joint_fr_reference_diagnostic.csv")
    summary=frozen["branches"]
    for name,pack in variants.items():
        p=pack["joint"]
        summary.append(dict(split="test",branch=name,**gates(p,s,c)))
        detail.extend(details("test",name,p,s,c))
    output=[]
    for j,row in enumerate(rows):
        for t,tier in enumerate(TIERS):
            r=dict(id=row["id"],group=row["group"],tier=tier,content=float(c[t,j]))
            for k,style in enumerate(st.STYLES):
                r[f"pure_{style}"]=float(s[j,k])
                r[f"joint_{style}"]=float(jd.label_joint(s[j,k],c[t,j]))
                for name,pack in variants.items():
                    r[f"{name}_{style}"]=float(pack["joint"][t,j,k])
            output.append(r)
    st.dump_csv(HERE/"joint_fr_test_predictions.csv",output)
    st.dump_csv(HERE/"joint_fr_reference_diagnostic.csv",detail)
    write_report(summary,True)
    test_gate=next(r for r in summary if r["split"]=="test" and r["branch"]==frozen["name"])
    st.dump_json(receipt,dict(status="complete",freeze_sha256=st.sha(freeze_path),
        test_opened_after_freeze=True,targets=len(rows),pairs=len(output),test_gates=test_gate,
        predictions_sha256=st.sha(HERE/"joint_fr_test_predictions.csv"),
        pairs_sha256=st.sha(HERE/"test_pairs.csv")))


def predict_inventory(args):
    frozen=json.loads((HERE/"joint_fr_frozen.json").read_bytes())
    test=json.loads((HERE/"joint_fr_test_receipt.json").read_bytes())
    assert test["status"]=="complete" and test["test_gates"]["all_pass"]
    assert test["freeze_sha256"]==st.sha(HERE/"joint_fr_frozen.json")
    path=HERE/"joint_fr_fp16.pt"
    assert frozen["checkpoint_sha256"]==st.sha(path)
    state=torch.load(path,map_location="cpu",weights_only=True)
    model=restore(frozen["init"],frozen["layer4"],state).eval()
    rows=st.csv_rows(args.input) if args.input.suffix==".csv" else json.loads(args.input.read_bytes())
    for i in range(0,len(rows),args.batch):
        batch=rows[i:i+args.batch]
        a,b=[],[]
        for r in batch:
            for role,dst in (("image",a),("reference",b)):
                filename=st.ROOT/r[role]
                actual=st.sha(filename)
                expect=r.get(f"{role}_sha256") or (r.get("sha256") if role=="image" else None)
                if expect:
                    assert actual==expect
                r[f"joint_fr_{role}_sha256"]=actual
                dst.append(pixels(jd.read_image(filename)))
        with torch.inference_mode():
            predictions=model(to_image(torch.stack(a)),to_image(torch.stack(b)))[0].cpu().tolist()
        for r,p in zip(batch,predictions,strict=True):
            assert all(0<=v<=1 for v in p)
            r["style_topiq_fr_v2"]=p[st.STYLES.index(r["style"])]
            r["style_topiq_fr_v2_target"]=r["style_topiq_fr_v2"]
            r["style_topiq_fr_v2_content"]=p[10]
            for j,style in enumerate(st.STYLES):
                r[f"style_topiq_fr_v2__{style}"]=p[j]
                r[f"style_topiq_fr_v2_pure_{style}"]=p[j+11]
    st.dump_csv(args.predictions,rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path)
    p.add_argument("--predictions",type=Path)
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--output",type=Path,default=Path(tempfile.gettempdir())/"joint-fr-weights")
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if a.input:
        predict_inventory(a)
    else:
        train(a)
        if (HERE/"joint_fr_frozen.json").is_file():
            evaluate_sealed(a)


if __name__=="__main__":
    main()
