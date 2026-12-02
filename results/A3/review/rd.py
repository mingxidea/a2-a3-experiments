"""Image-domain Stage 2 with upstream learned CDF and real CompressAI rANS packets."""
import base64
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import zlib

import numpy as np
import torch
from torch import nn
from experiment import WORK,CLOUD,RX,SOURCES,packet
from upstream.entropy_models import BitEstimator

K=8192
# Each operating point uses its target only for scale initialization and checkpoint
# selection. RD updates differentiate the velocity and estimated-rate losses.
POINTS=(("R030",.030,.45),("R050",.050,.12),("R100",.100,.028),("R160",.160,.006))
STEPS=40
EXT=CLOUD/"a2-style-compressai-demo/denv/lib/python3.12/site-packages/compressai"

def extension(name):
    filename=next(EXT.glob(name+".*.so"))
    spec=importlib.util.spec_from_file_location(name,filename)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

ANS=extension("ans")
CXX=extension("_CXX")

def decode_symbols(h,body):
    cdf=np.frombuffer(zlib.decompress(base64.b64decode(h["cdf_u32_zlib"])),dtype="<u4").tolist()
    assert cdf[0]==0 and cdf[-1]==65536 and all(b>a for a,b in zip(cdf,cdf[1:]))
    result=ANS.RansDecoder().decode_with_indexes(body,[0]*h["size"],[cdf],[len(cdf)],[h["offset"]])
    return np.asarray(result,dtype=np.int32)

def initialized_prior(std,device):
    model=BitEstimator(1,1).to(device)
    # Initialize the composed logistic CDF at the Stage 1 symbol dispersion.
    slope=(math.pi/(math.sqrt(3)*max(std,.15)))**.25
    with torch.no_grad():
        for layer in (model.f1,model.f2,model.f3,model.f4):
            layer.h.fill_(math.log(math.expm1(slope)))
            layer.b.zero_()
            if layer.a is not None:
                layer.a.zero_()
    return model

@torch.no_grad()
def encode(meta,theta,scale,prior,index):
    s=float(scale)
    codes=torch.round(theta.detach()/s).int().cpu().numpy()
    radius=min(max(1,int(np.abs(codes).max())),127)
    x=torch.arange(-radius,radius+1,device=index.device).float().view(1,1,-1)
    pmf=prior.get_prob(x,index).flatten().double()
    tail=(1-pmf.sum()).clamp_min(1e-9).view(1)
    pmf=torch.cat([pmf,tail])
    cdf=CXX.pmf_to_quantized_cdf((pmf/pmf.sum()).cpu().tolist(),16)
    compressed=ANS.RansEncoder().encode_with_indexes(codes.tolist(),[0]*len(codes),[cdf],[len(cdf)],[-radius])
    table=base64.b64encode(zlib.compress(np.asarray(cdf,dtype="<u4").tobytes(),9)).decode("ascii")
    header=packet.canonical_json(dict(meta,bits=32,size=len(codes),scale=s,offset=-radius,cdf_u32_zlib=table))
    prefix=b"A3R1"+struct.pack("<H",len(header))+header+compressed
    return prefix+hashlib.sha256(prefix).digest(),(codes.astype("float64")*s).astype("<f4")

def initial(theta,meta,target,index):
    std=theta.std().item()
    low,high=std/150,std*6
    best=None
    for _ in range(16):
        s=math.sqrt(low*high)
        prior=initialized_prior(std/s,index.device)
        body,_=encode(meta,theta,s,prior,index)
        bpp=(len(body)+11)*8/(meta["source_width"]*meta["source_height"])
        if best is None or abs(bpp-target)<best[0]:
            best=(abs(bpp-target),s,prior)
        if bpp>target:
            low=s
        else:
            high=s
    return best[1:]

def train_point(backend,z,emb,src,meta,seedvec,tag,target,weight,upper_offset=0.):
    run=WORK/("rd-upper" if upper_offset else "rd-fit")/f"{src}-{tag}"
    run.mkdir(parents=True,exist_ok=True)
    if (run/"training.json").exists():
        return
    shared=backend.model.unilora_theta_d
    assert all(m.unilora_theta_d is shared for m in backend.model.modules() if hasattr(m,"unilora_indices_A"))
    theta=shared["default"]
    with torch.no_grad():
        theta.copy_(torch.from_numpy(seedvec).to(theta))
    theta.requires_grad_(True)
    index=torch.zeros(1,device="cuda",dtype=torch.long)
    start_s,prior=initial(theta,meta,target+upper_offset,index)
    log_scale=nn.Parameter(torch.tensor(math.log(start_s),device="cuda"))
    optimizer=torch.optim.AdamW([{"params":[theta],"lr":.001},{"params":[log_scale],"lr":.005},
                                 {"params":prior.parameters(),"lr":.01}],weight_decay=0)
    rng=torch.Generator(device="cuda").manual_seed(42)
    noise_rng=torch.Generator(device="cuda").manual_seed(73)
    history=[]; candidates=[]
    for step in range(1,STEPS+1):
        optimizer.zero_grad(set_to_none=True)
        s=log_scale.exp()
        y=theta/s+torch.rand(theta.shape,device="cuda",generator=noise_rng)-.5
        rate=-torch.log2(prior.get_prob(y.view(1,1,-1),index)).sum()/(meta["source_width"]*meta["source_height"])
        noisy,t,velocity=backend.training_batch(z,rng)
        # All 240 layers reference the same ParameterDict. Keep the dithered
        # vector installed through backward, including checkpoint recomputation.
        shared._parameters["default"]=y*s
        try:
            with torch.autocast("cuda",dtype=backend.dtype):
                loss_vel=torch.nn.functional.mse_loss(backend.predict(noisy,t,emb),velocity)
            loss=loss_vel+weight*rate
            loss.backward()
        finally:
            shared._parameters["default"]=theta
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in (theta,log_scale,prior.f1.h))
        optimizer.step()
        history.append(dict(step=step,velocity=float(loss_vel.detach()),estimated_bpp=float(rate.detach()),
                            total=float(loss.detach()),scale=float(log_scale.detach().exp())))
        if step in (20,30,40):
            body,expected=encode(meta,theta,log_scale.detach().exp(),prior,index)
            bpp=8*(len(body)+11)/(meta["source_width"]*meta["source_height"])
            candidates.append((abs(bpp-target),-step,body,expected,bpp))
    eligible=[c for c in candidates if c[-1]>=target] if upper_offset else []
    _,negative_step,body,expected,bpp=min(eligible or candidates,key=lambda x:x[:2])
    (run/"content.bin").write_bytes(body)
    np.save(run/"reference.npy",expected)
    data=dict(source=src,k=K,target=target,lambda_rate=weight,steps=STEPS,selected_step=-negative_step,
              initial_scale=start_s,initial_target_bpp=target+upper_offset,measured_bpp=bpp,history=history,
              initial_theta_sha256=hashlib.sha256(seedvec.astype("<f4").tobytes()).hexdigest(),
              final_theta_change_l2=float(torch.linalg.vector_norm(theta.detach()-torch.from_numpy(seedvec).to(theta))),
              final_log_scale_gradient=float(log_scale.grad),final_entropy_gradient_norm=float(prior.f1.h.grad.norm()),
              source_entropy_model_sha256=hashlib.sha256((WORK/"upstream/entropy_models.py").read_bytes()).hexdigest())
    (run/"training.json").write_text(json.dumps(data,indent=1))
    print(src,tag,bpp,flush=True)

def train(refine=False):
    import os
    import receiver
    incomplete=list(SOURCES)
    if not incomplete:
        return
    runtime=SimpleNamespace(model=CLOUD/"vaa-r5/models/Qwen-Image",upstream=CLOUD/"vaa-r5/src/upstream",
                            vaa=CLOUD/"omni22-cfg-trial-20261120/runtime")
    receiver.native.gpu_identity(runtime)
    backend=receiver.native.AnchorQwen(runtime)
    metas={s:packet.read_packet(RX/f"content/{s}.vup")[0] for s in SOURCES}
    embeds=backend.embed([h["caption"] for h in metas.values()])
    torch.manual_seed(42)
    backend.inject(1,K,0)
    backend.model.enable_gradient_checkpointing()
    for src in incomplete:
        meta=metas[src]
        backend.model.to("cpu")
        receiver.native.codec.clear_memory()
        row=dict(image=str(Path(os.environ["VAA_CODE_ROOT"])/f"input/sources/{src}.png"),caption=meta["caption"])
        z=backend.latents(row,meta["width"],meta["height"],42)
        backend.model.to("cuda").train()
        emb=[v.cuda() for v in embeds[meta["caption"]]]
        seedvec=np.load(WORK/f"fits/{src}-{K}.npy")
        for args in (POINTS[-1:] if refine else POINTS):
            train_point(backend,z,emb,src,meta,seedvec,*args,upper_offset=.012 if refine else 0.)
        if refine:
            assert json.loads((WORK/f"rd-upper/{src}-R160/training.json").read_bytes())["measured_bpp"]>=.16

def rd_points(src,meta,upper=False):
    for tag,*_ in (POINTS[-1:] if upper else POINTS):
        run=WORK/("rd-upper" if upper else "rd-fit")/f"{src}-{tag}"
        yield tag,(run/"content.bin").read_bytes(),np.load(run/"reference.npy")

if __name__=="__main__":
    train(refine=sys.argv[1:]==["refine"])
