"""Official Qwen direct forced 2AFC with original and exchanged candidate slots."""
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

from persona_score import PANEL, OMNI, panel, question
from run_official import MODEL_ID, REVISION, OUT, ROOT, WORK, hash_path, kodak_manifest, manifest, rows

RAW = OUT / "official-direct2afc.jsonl"
KODAK = ROOT / "results/A5/human-rate-audit/human_rate_audit_pairs_key.csv"
ORDER = {"original": ("A", "B"), "swapped": ("B", "A")}
BASELINES = ("r03", "higher_bpp", "gpt")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def dump_csv(path, data):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def direction(a, b):
    return "A" if float(a) > float(b) else "B" if float(b) > float(a) else "tie"


def pair_inputs():
    omni_assets = {item["target_sha256"]: ROOT / item["target_path"] for item in manifest()}
    kodak_assets = {item["target_sha256"]: ROOT / item["target_path"] for item in kodak_manifest()}
    omni_scores = {r["image_sha256"]:r for r in rows(OMNI)}
    cases = []
    for dataset, source, assets in (("Kodak",rows(KODAK),kodak_assets),("Omni",panel(),omni_assets)):
        for row in source:
            style = row["style"]
            hashes = {side:row[f"{side}_sha256"] for side in ("A","B")}
            entries = {side:assets[digest] for side,digest in hashes.items()}
            if dataset == "Kodak":
                r03 = direction(row["A_nr_r03"],row["B_nr_r03"])
                high = direction(row["A_bpp"],row["B_bpp"])
                gpt = None
            else:
                aa,bb=(omni_scores[hashes[side]] for side in ("A","B"))
                r03 = direction(aa[f"r03_{style}"],bb[f"r03_{style}"])
                gpt = direction(aa[f"label_{style}"],bb[f"label_{style}"])
                high = None
            cases.append(dict(dataset=dataset,pair_id=row["pair_id"],style=style,hashes=hashes,assets=entries,
                              r03=r03,higher_bpp=high,gpt=gpt))
    if Counter(row["dataset"] for row in cases) != {"Kodak":60,"Omni":40}:
        raise ValueError("Expected the frozen 60 Kodak and 40 Omni main pairs")
    return cases


def instructions(style):
    prior, source_digest, _ = question(style)
    taste = prior.split("\n\n",1)[1]
    instruction = ("你是一位观众。请按以下第一人称口味比较这两张候选图，"
                   "选出你个人更喜欢的一张。必须在 A 和 B 中选择一张，即使差异很小。"
                   "只输出单个大写字母 A 或 B，不输出解释。\n\n" + taste)
    return instruction, source_digest


def infer(model_path):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0,str(ROOT/"work/kodak-nr/qrealign/packages"))
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    transformers.utils.logging.disable_progress_bar()
    runtime = dict(model=MODEL_ID,revision=REVISION,weights_sha256=hash_path(model_path/"model.safetensors"),
                   dtype="bfloat16",device="cuda",transformers=transformers.__version__,torch=torch.__version__)
    joint = read_jsonl(OUT/"official-qwen3-vl-2b.jsonl")
    if runtime != joint[0]["runtime"]:
        raise ValueError("2AFC and official joint models must match")
    cases = pair_inputs()
    seen = set()
    if RAW.exists():
        previous = read_jsonl(RAW)
        if any(row["runtime"] != runtime for row in previous):
            raise ValueError("Runtime changed")
        seen = {(row["dataset"],row["pair_id"],row["order"]) for row in previous}
    proc = AutoProcessor.from_pretrained(model_path,local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_path,dtype=torch.bfloat16,
            device_map={"":"cuda"},local_files_only=True,attn_implementation="sdpa").eval()
    prompts = {style:instructions(style) for style in {case["style"] for case in cases}}
    begin = monotonic()
    with torch.inference_mode(), RAW.open("a",encoding="utf-8",newline="\n") as stream:
        for index,case in enumerate(cases,1):
            dataset, pair_id, style = (case[k] for k in ("dataset","pair_id","style"))
            if all((dataset,pair_id,order) in seen for order in ORDER):
                continue
            bitmaps = {}
            for side,path in case["assets"].items():
                if hash_path(path) != case["hashes"][side]:
                    raise ValueError(f"Image SHA mismatch: {dataset}/{pair_id}/{side}")
                with Image.open(path) as opened:
                    image = opened.convert("RGB")
                    image.thumbnail((512,512),Image.Resampling.BICUBIC)
                bitmaps[side] = image
            text, persona_hash = prompts[style]
            for order,(first,second) in ORDER.items():
                if (dataset,pair_id,order) in seen:
                    continue
                content = [{"type":"text","text":text + "\n\n候选 A："},
                           {"type":"image","image":bitmaps[first]},
                           {"type":"text","text":"候选 B："},
                           {"type":"image","image":bitmaps[second]}]
                messages = [{"role":"user","content":content}]
                data = proc.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                                return_dict=True,return_tensors="pt").to("cuda")
                tokens = model.generate(**data,do_sample=False,max_new_tokens=8)
                raw = proc.decode(tokens[0,data["input_ids"].shape[-1]:],skip_special_tokens=True)
                match = re.fullmatch(r"\s*([AB])\s*",raw)
                slot = match[1] if match else None
                record = dict(dataset=dataset,pair_id=pair_id,style=style,order=order,
                              A_slot_sha256=case["hashes"][first],B_slot_sha256=case["hashes"][second],
                              A_slot_size=bitmaps[first].size,B_slot_size=bitmaps[second].size,
                              raw=raw,selected_slot=slot,selected_entity={"A":first,"B":second}.get(slot),
                              persona_source_sha256=persona_hash,prompt_sha256=sha256(text.encode()).hexdigest(),
                              runtime=runtime)
                stream.write(json.dumps(record,ensure_ascii=False)+"\n")
                stream.flush()
            if index % 10==0 or index==len(cases):
                print(f"Direct 2AFC {index}/{len(cases)}; {monotonic()-begin:.1f}s",flush=True)


def analyze():
    cases = pair_inputs()
    records = read_jsonl(RAW)
    by_key = {(r["dataset"],r["pair_id"],r["order"]):r for r in records}
    expected = {(r["dataset"],r["pair_id"],order) for r in cases for order in ORDER}
    if len(records) != len(by_key) or set(by_key) != expected:
        raise ValueError("Expected both orders for all 100 main pairs")
    if any(r["runtime"] != records[0]["runtime"] for r in records):
        raise ValueError("Mixed inference runtime")
    details = []
    for case in cases:
        dataset,pair_id,style = (case[k] for k in ("dataset","pair_id","style"))
        variants = {order:by_key[dataset,pair_id,order] for order in ORDER}
        for order, (first,second) in ORDER.items():
            response=variants[order]
            if response["style"] != style or response["A_slot_sha256"] != case["hashes"][first] or response["B_slot_sha256"] != case["hashes"][second]:
                raise ValueError("Candidate identity changed between orders")
            if response["selected_entity"] != {"A":first,"B":second}.get(response["selected_slot"]):
                raise ValueError("Selected entity does not match selected slot")
        original,swapped=(variants[order]["selected_entity"] for order in ORDER)
        valid = original is not None and swapped is not None
        stable = valid and original == swapped
        row = dict(dataset=dataset,pair_id=pair_id,style=style,A_sha256=case["hashes"]["A"],B_sha256=case["hashes"]["B"],
                   original_slot=variants["original"]["selected_slot"],swapped_slot=variants["swapped"]["selected_slot"],
                   original_entity=original,swapped_entity=swapped,both_valid=valid,stable=stable,
                   stable_winner=original if stable else None)
        for name in BASELINES:
            row[name+"_direction"] = case[name]
            row[name+"_agreement"] = (original == case[name]) if stable and case[name] in ("A","B") else None
        details.append(row)
    dump_csv(OUT/"official-direct2afc-pairs.csv",details)
    summaries = []
    for dataset in ("Kodak","Omni"):
        subset = [r for r in details if r["dataset"]==dataset]
        counts = {}
        for order in ORDER:
            votes = [row[order+"_slot"] for row in subset if row[order+"_slot"] is not None]
            counts[order+"_valid"] = len(votes)
            counts[order+"_first"] = votes.count("A")
        total_valid=sum(counts[k+"_valid"] for k in ORDER)
        first=sum(counts[k+"_first"] for k in ORDER)
        stable=sum(row["stable"] for row in subset)
        both=sum(row["both_valid"] for row in subset)
        aggregate=dict(dataset=dataset,pairs=len(subset),valid_calls=total_valid,first_slot_count=first,
                       first_slot_fraction=first/total_valid if total_valid else None,both_valid_pairs=both,
                       stable_pairs=stable,stable_fraction=stable/both if both else None,**counts)
        for name in BASELINES:
            eligible=[row[name+"_agreement"] for row in subset if row[name+"_agreement"] is not None]
            aggregate[name+"_agreement_count"]=sum(eligible)
            aggregate[name+"_eligible_stable_pairs"]=len(eligible)
        summaries.append(aggregate)
    dump_csv(OUT/"official-direct2afc-summary.csv",summaries)
    payload=dict(results=summaries,human_ratings_used=0,raw_sha256=hash_path(RAW),
                 omni_pairs_sha256=hash_path(PANEL),kodak_pairs_sha256=hash_path(KODAK),
                 runtime=records[0]["runtime"])
    (OUT/"official-direct2afc-receipt.json").write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("check","infer","analyze"))
    parser.add_argument("--model",type=Path,default=WORK/"models/Qwen3-VL-2B-Instruct")
    args=parser.parse_args()
    if args.mode=="check":
        cases=pair_inputs()
        print(dict(Counter(case["dataset"] for case in cases)))
        for style in {case["style"] for case in cases}:
            instructions(style)
    elif args.mode=="infer":
        infer(args.model)
    else:
        analyze()
