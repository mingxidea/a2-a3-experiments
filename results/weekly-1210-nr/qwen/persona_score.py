"""Blind single-persona Qwen scoring and teacher agreement on the fixed 40-pair panel."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from time import monotonic

from run_official import MODEL_ID, REVISION, OUT, ROOT, WORK, hash_path, manifest, rows

PANEL = ROOT / "results/weekly-1210-nr/human/omni_pairs_private.csv"
OMNI = ROOT / "results/weekly-1210-nr/omni/per-image-predictions.csv"
RAW = OUT / "official-persona40.jsonl"
HUMAN_DEV = ROOT / "results/omni22/human-review-20261120/2521f3b1baa3/preferences.csv"
HUMAN_RAW = OUT / "official-human-dev40.jsonl"
SLICES = {"Vector": (1,2), "Pop_Art": (2,), "LEGO": (2,3), "Line": (1,), "Poly": (1,),
          "Origami": (1,2), "Oil_Painting": (1,2), "3D_Chibi": (1,),
          "Rick_Morty": (2,3), "Ghibli": (2,)}
VIEWS = ("qwen_joint", "qwen_persona", "r03")


def panel():
    pairs = [row for row in rows(PANEL) if not row["repeat_of"]]
    if len(pairs) != 40 or {r["style"] for r in pairs} != set(SLICES):
        raise ValueError("Unexpected frozen 40 main-pair panel")
    return pairs


def question(style):
    biography = ROOT / "results/omni22/raters" / f"{style}.md"
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", biography.read_text(encoding="utf-8-sig")) if p.strip()]
    taste = "\n\n".join(paragraphs[i] for i in SLICES[style])
    if re.search(r"gpt-|匿名|缩略图|评分模型|打乱|联系表", taste, re.I):
        raise ValueError(f"Non-taste material entered persona prompt: {style}")
    prompt = ("你是一位观众。请采用下面的第一人称口味，独立评价眼前这张图符合你个人喜好的程度。"
              "只看当前图像，题材不限。你的分数表达偏好强度。"
              "1–2 几乎不喜欢，3–4 有少数合口味处，5–6 有明显吸引力，7–8 很符合口味，"
              "9–10 特别喜欢。只返回一个 1 到 10 的整数，不输出解释。\n\n" + taste)
    return prompt, hash_path(biography), SLICES[style]


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_csv(path, records):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def human_items():
    selected = {(r["image_sha256"],r["style"]):r["image"] for r in rows(HUMAN_DEV)
                if r["style"] in SLICES and r["split"] == "dev"}
    if len(selected) != 40 or len({key[1] for key in selected}) != 5:
        raise ValueError("Unexpected independent dev panel")
    return selected


def infer(model_path, human_dev=False):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0,str(ROOT/"work/kodak-nr/qrealign/packages"))
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration

    transformers.utils.logging.disable_progress_bar()
    direct = jsonl(OUT/"official-qwen3-vl-2b.jsonl")
    runtime = dict(model=MODEL_ID,revision=REVISION,weights_sha256=hash_path(model_path/"model.safetensors"),
                   dtype="bfloat16",device="cuda",transformers=transformers.__version__,torch=torch.__version__)
    if runtime != direct[0]["runtime"]:
        raise ValueError("Official joint and persona models must match")
    if human_dev:
        items = human_items()
    else:
        wanted = {(pair[side+"_sha256"],pair["style"]) for pair in panel() for side in ("A","B")}
        assets = {r["target_sha256"]:r["target_path"] for r in manifest()}
        items = {key:assets[key[0]] for key in wanted}
    output = HUMAN_RAW if human_dev else RAW
    completed = set()
    if output.exists():
        old = jsonl(output)
        if any(r["runtime"] != runtime for r in old):
            raise ValueError("Persona runtime changed")
        completed = {(r["image_sha256"],r["style"]) for r in old}
    proc = AutoProcessor.from_pretrained(model_path,local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_path,dtype=torch.bfloat16,
            device_map={"":"cuda"},local_files_only=True,attn_implementation="sdpa").eval()
    prompts = {style:question(style) for style in SLICES}
    begin = monotonic()
    ordered = sorted(items,key=lambda key:sha256(":".join(key).encode()).hexdigest())
    reusable = {(r["image_sha256"],r["style"]):r for r in jsonl(RAW)} if human_dev else {}
    with torch.inference_mode(), output.open("a",encoding="utf-8",newline="\n") as stream:
        for index,(digest,style) in enumerate(ordered,1):
            if (digest,style) in completed:
                continue
            png = ROOT / items[digest,style]
            if hash_path(png) != digest:
                raise ValueError(f"Image hash mismatch: {digest}")
            with Image.open(png) as opened:
                image = opened.convert("RGB")
                image.thumbnail((512,512),Image.Resampling.BICUBIC)
            prompt, persona_hash, sections = prompts[style]
            prompt_digest = sha256(prompt.encode()).hexdigest()
            old_record = reusable.get((digest,style))
            if old_record and old_record["runtime"] == runtime and old_record["prompt_sha256"] == prompt_digest:
                stream.write(json.dumps(old_record,ensure_ascii=False)+"\n")
                stream.flush()
                continue
            request = [{"role":"user","content":[{"type":"image","image":image},{"type":"text","text":prompt}]}]
            data = proc.apply_chat_template(request,tokenize=True,add_generation_prompt=True,
                                            return_dict=True,return_tensors="pt").to("cuda")
            tokens = model.generate(**data,do_sample=False,max_new_tokens=16)
            answer = proc.decode(tokens[0,data["input_ids"].shape[-1]:],skip_special_tokens=True)
            response = re.fullmatch(r"\s*([1-9]|10)\s*",answer)
            record = dict(image_sha256=digest,style=style,rating=int(response[1]) if response else None,
                          raw=answer,prompt_sha256=prompt_digest,
                          persona_source_sha256=persona_hash,persona_paragraph_indices=sections,
                          input_size=image.size,runtime=runtime)
            stream.write(json.dumps(record,ensure_ascii=False)+"\n")
            stream.flush()
            if index % 10 == 0 or index == len(ordered):
                print(f"Persona {index}/{len(ordered)}; {monotonic()-begin:.1f}s",flush=True)


def compare():
    from scipy.stats import pearsonr, spearmanr, kendalltau
    score_rows = jsonl(RAW)
    persona = {(r["image_sha256"],r["style"]):r["rating"] for r in score_rows}
    if len(persona) != len(score_rows):
        raise ValueError("Duplicate persona response")
    joint = {r["image_sha256"]:r["ratings"] for r in jsonl(OUT/"official-qwen3-vl-2b.jsonl")
             if r["variant"]=="original_order"}
    omni = {r["image_sha256"]:r for r in rows(OMNI)}
    pairs = panel()
    expected = {(pair[side+"_sha256"],pair["style"]) for pair in pairs for side in ("A","B")}
    if set(persona) != expected:
        raise ValueError("Persona response inventory does not match the frozen pairs")
    images = {}
    predicted_pairs = []
    for row in pairs:
        style = row["style"]
        panel_scores = {}
        for side in ("A","B"):
            digest = row[f"{side}_sha256"]
            baseline = omni[digest]
            if baseline["id"] != row[f"{side}_id"]:
                raise ValueError("Panel ID and image hash disagree")
            qwen = joint.get(digest)
            scores = dict(qwen_joint=qwen[style] if qwen else None,
                          qwen_persona=persona[digest,style],r03=float(baseline[f"r03_{style}"]),
                          gpt_label=float(baseline[f"label_{style}"]))
            images[digest,style] = dict(image_sha256=digest,style=style,**scores)
            panel_scores[side] = scores
        for metric in VIEWS:
            a,b = (panel_scores[side][metric] for side in ("A","B"))
            ga,gb = (panel_scores[side]["gpt_label"] for side in ("A","B"))
            winner = "invalid" if a is None or b is None else "tie" if a == b else "A" if a>b else "B"
            teacher = "tie" if ga==gb else "A" if ga>gb else "B"
            predicted_pairs.append(dict(pair_id=row["pair_id"],style=style,predictor=metric,A=a,B=b,
                                        prediction=winner,gpt_label_preference=teacher,
                                        teacher_agreement=winner==teacher,
                                        common_valid=all(panel_scores[side][view] is not None for view in VIEWS
                                                         for side in ("A","B"))))
    write_csv(OUT/"official-persona-items.csv",list(images.values()))
    write_csv(OUT/"official-persona-pairs.csv",predicted_pairs)
    estimates = []
    for style in SLICES:
        common = [r for r in images.values() if r["style"]==style and all(r[view] is not None for view in VIEWS)]
        for metric in VIEWS:
            x,y=[r[metric] for r in common],[r["gpt_label"] for r in common]
            defined = len(set(x))>1 and len(set(y))>1
            style_pairs = [r for r in predicted_pairs if r["style"]==style and r["predictor"]==metric
                           and r["common_valid"] and r["gpt_label_preference"]!="tie"]
            estimates.append(dict(style=style,predictor=metric,n_images=len(common),
                                  srcc=float(spearmanr(x,y).statistic) if defined else None,
                                  plcc=float(pearsonr(x,y).statistic) if defined else None,
                                  krcc=float(kendalltau(x,y).statistic) if defined else None,
                                  n_pairs=len(style_pairs),wins=sum(r["teacher_agreement"] for r in style_pairs),
                                  ties=sum(r["prediction"]=="tie" for r in style_pairs)))
    write_csv(OUT/"official-persona-agreement.csv",estimates)
    receipt=dict(pairs=len(pairs),unique_image_personas=len(images),invalid_persona_results=sum(x is None for x in persona.values()),
                 human_ratings_used=0, outcomes={metric:dict(Counter(
                  "invalid" if not row["common_valid"] else "teacher_tie" if row["gpt_label_preference"]=="tie" else
                  "predictor_tie" if row["prediction"]=="tie" else "agree" if row["teacher_agreement"] else "disagree"
                  for row in predicted_pairs if row["predictor"]==metric)) for metric in VIEWS},
                 panel_sha256=hash_path(PANEL),persona_responses_sha256=hash_path(RAW))
    (OUT/"official-persona-receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("check","infer","compare"))
    parser.add_argument("--model",type=Path,default=WORK/"models/Qwen3-VL-2B-Instruct")
    parser.add_argument("--human-dev",action="store_true")
    args=parser.parse_args()
    if args.mode=="check":
        for style in SLICES: question(style)
        if args.human_dev:
            print(len(human_items()))
        else:
            pairs = panel()
            print(len(pairs),len({(p[k+"_sha256"],p["style"]) for p in pairs for k in ("A","B")}))
    elif args.mode=="infer":
        infer(args.model,args.human_dev)
    else:
        compare()
