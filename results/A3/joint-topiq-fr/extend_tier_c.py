"""Continue deterministic legal Tier-C searches only where the initial six missed."""
import hashlib
import csv
import json

import numpy as np
import torch

import joint_data as jd
import style_topiq as st

ATTEMPTS = 18

def pixel_hash(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def extend(dino, rows, path, calibration):
    entries=st.csv_rows(path)
    by_id={r["id"]:r for r in rows}
    bounds=(.15,.65)
    pending=[r for r in entries if not bounds[0]<=float(r["degraded_c"])<=bounds[1]]
    if not pending:
        return {"pairs":len(entries),"initial_in_band":len(entries),"residual":0,"searches":[]}
    raw=jd.batch_encode(dino,[lambda r=r:jd.read_image(st.ROOT/by_id[r["id"]]["target_path"]) for r in pending],"tier-C residual targets")
    vectors=dict(zip((r["id"] for r in pending),raw,strict=True))
    seen={}
    for e in pending:
        r=by_id[e["id"]]
        original=jd.read_image(st.ROOT/r["reference_path"])
        seen[e["id"]]={pixel_hash(jd.distortion(original,r,j)) for j in range(6)}
    n_start=len(pending)
    steps=[]
    for j in range(6,ATTEMPTS):
        chosen=[]; images=[]; hashes=[]
        for e in pending:
            r=by_id[e["id"]]
            original=jd.read_image(st.ROOT/r["reference_path"])
            image=jd.distortion(original,r,j)
            sha=jd.png_hash(image)
            if sha not in seen[e["id"]]:
                seen[e["id"]].add(sha)
                chosen.append(e); images.append(image); hashes.append(sha)
        if chosen:
            vec=jd.batch_encode(dino,[lambda im=im:im for im in images],f"tier-C extra {j}")
            for pos,(e,t,h) in enumerate(zip(chosen,vec,hashes,strict=True)):
                score=float(jd.content(vectors[e["id"]]@t,calibration))
                old=float(e["degraded_c"])
                if max(.15-score,score-.65,0) < max(.15-old,old-.65,0):
                    e.update(variant=j,degraded_ref_png_sha256=jd.png_hash(images[pos]),degraded_c=score)
        remaining=[r for r in pending if not .15<=float(r["degraded_c"])<=.65]
        steps.append(dict(variant=j,candidates=len(pending),unique_changes=len(chosen),new_in_band=len(pending)-len(remaining)))
        pending=remaining
        if not pending:
            break
    st.dump_csv(path,entries)
    result=dict(pairs=len(entries),initial_in_band=len(entries)-n_start,final_in_band=len(entries)-len(pending),
                residual=len(pending),below=sum(float(r["degraded_c"])<.15 for r in pending),
                above=sum(float(r["degraded_c"])>.65 for r in pending),searches=steps,
                mean_by_tier={k:float(np.mean([float(r[k]) for r in entries])) for k in ("matched_c","degraded_c","mismatched_c")},
                matched_above_degraded=sum(float(r["matched_c"])>float(r["degraded_c"]) for r in entries))
    return result


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    dino=jd.DINO()
    p=jd.HERE/"content_calibration.json"
    calibration=json.loads(p.read_bytes())
    result={}
    for split,rows in jd.dataset(("train","dev")).items():
        result[split]=extend(dino,rows,jd.HERE/f"{split}_pairs.csv",calibration)
        calibration[f"degraded_coverage_{split}"]=result[split]
    calibration["degraded_max_seeded_attempts"]=ATTEMPTS
    st.dump_json(p,calibration)
    receipt=json.loads((jd.HERE/"pair_receipt.json").read_bytes())
    receipt.update(train_sha256=st.sha(jd.HERE/"train_pairs.csv"),dev_sha256=st.sha(jd.HERE/"dev_pairs.csv"),
                   calibration_sha256=st.sha(p),tier_c_search=ATTEMPTS)
    st.dump_json(jd.HERE/"pair_receipt.json",receipt)
    st.dump_json(jd.HERE/"tier_c_extension.json",result)


if __name__=="__main__":
    main()
