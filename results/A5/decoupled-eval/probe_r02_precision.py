"""Benchmark historical R02 CUDA precision settings against frozen intact A3 reference scores."""
from pathlib import Path
import json
import sys
import torch
from a5_runtime import STYLES,read,image,image_paths,setup
@torch.inference_mode()
def main():
    p=setup(Path(__file__).with_name("cloud_paths.json"),"cuda")
    old=p["model_repo"].parent
    sys.path.extend([str(old/"fr-r02"),str(old/"style-topiq-r01-training")])
    from fr_pairs import pixels
    from fr_content import load_base,load_head,predict_batch
    ckpt=old/"results-r01/fr-transfer-nr-post-attention/best.pt"
    base=load_base(p["model_repo"],ckpt,"cuda",expected_sha256="9dc200756fa7197bbdccf9af0ed66946bd54f07307d77ff9ac040df5eb716fa9")
    head,alpha=load_head(old/"results-fr-r02/fit/a05.pt",ckpt,"cuda")
    rows=read(p["final"]/"kodak-final/evaluation/kodak24_8rate_full_metrics_r03.csv")
    rows=rows[:80]
    pairs=[image_paths(r,p) for r in rows]
    images=[torch.stack([pixels(image(v[ix]),256) for v in pairs]).to("cuda") for ix in (0,1)]
    for matmul,conv,bs in [(False,True,i) for i in [1,2,4,8,12,16]]:
        torch.backends.cuda.matmul.allow_tf32=matmul
        torch.backends.cudnn.allow_tf32=conv
        outputs=[]
        for i in range(0,len(rows),bs):
            v=predict_batch(base,head,*[t[i:i+bs] for t in images],alpha)
            outputs.extend(zip(v["content"].reshape(-1).tolist(),v["calibrated"].tolist()))
        for scope in ("new","original"):
            delta=[(abs(float(r["fr_content_prediction"])-c),abs(float(r["fr_target_style_score"])-s[STYLES.index(r["style"])]))
                   for r,(c,s) in zip(rows,outputs) if r["asset_set"]==scope]
            print(matmul,conv,bs,scope,[max(j) for j in zip(*delta)],flush=True)
if __name__=="__main__":
    main()

