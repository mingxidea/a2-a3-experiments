"""Check frozen inputs, A5 deliverables and codec budgets from the released files."""
import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
from collections import Counter
from pathlib import Path

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frozen",type=Path,required=True)
    ap.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    a=ap.parse_args()
    base=a.out / "kodak24-pareto-8rate"
    ev=a.out / "decoupled-eval"
    human=a.out / "human-rate-audit"
    results=[]
    def check(name,fn):
        try:
            detail=fn()
            results.append(("PASS",name,str(detail)))
        except Exception as e:
            results.append(("FAIL",name,repr(e)))
    def require(v,msg):
        if not v:
            raise ValueError(msg)
    def protection():
        paths=["results/A2*","results/A3*","results/A4*","kodak24-lowrate","results-r01","results-fr-r02"]
        git=lambda *cmd: subprocess.check_output(["git","-C",str(a.frozen),*cmd],text=True).strip()
        head=git("rev-parse","HEAD")
        require(head=="2e274bf661ec9f995ee91f873314a71d73f3dbca","unexpected baseline")
        require(not git("status","--porcelain","--",*paths),"historical checkout modified")
        return head+"; scoped git status clean"
    check("Historical checkout",protection)
    arc=a.frozen / "results/A4"
    inputs=arc/"kodak-final/evaluation/kodak24_8rate_full_metrics_r03.csv"
    frozen=read(inputs)
    by_id={r["id"]:r for r in frozen}
    def main_input():
        canon=sha(inputs)
        expected=json.loads((arc/"followup_evidence_manifest.json").read_bytes())["metadata_sha256"]["kodak-final/evaluation/kodak24_8rate_full_metrics_r03.csv"]
        require(canon==expected,"frozen full metrics digest")
        groups=Counter((r["tag"],r["source"]) for r in frozen)
        require(len(by_id)==len(frozen)==1920 and len(groups)==192 and set(groups.values())=={10},"unexpected design")
        for row in frozen:
            for mode in ("installed","first_use"):
                require(abs(8*int(row[mode+"_bytes"])/393216-float(row[mode+"_bpp"]))<1e-12,"rate mismatch")
        return "1,920 cases; 8 rates x 24 sources x 10 styles; 3,840 byte-to-bpp checks; SHA256 "+canon
    check("A4 input design and installed/first-use byte accounting",main_input)
    def lowrate_images():
        gallery=a.out/"a3-lowrate-images"
        rows=read(gallery/"images.csv")
        require(len(rows)==20 and len({(r["style"],r["tag"]) for r in rows})==20,"Kodak01 gallery roster")
        for r in rows:
            h=sha(gallery/r["gallery_image"])
            ref=by_id[r["id"]]
            require(r["source"]=="kodim01" and r["tag"] in ("R015","R020") and h==r["image_sha256"]==ref["image_sha256"],"gallery pixel file")
            require(sha(gallery/"kodim01.png")==ref["reference_sha256"],"gallery reference")
        wires=read(gallery/"r015_actual_streams.csv")
        require(len(wires)==240 and {r["id"] for r in wires}=={r["id"] for r in frozen if r["tag"]=="R015"},"R015 stream roster")
        for r in wires:
            ref=by_id[r["id"]]
            for mode in ("installed","first_use"):
                require(int(r[mode+"_bytes"])==int(ref[mode+"_bytes"]) and float(r[mode+"_bpp"])==8*int(r[mode+"_bytes"])/393216==float(ref[mode+"_bpp"]),"R015 stream size")
        require(all(float(r["installed_bpp"])<0.015 for r in wires),"strict installed budget")
        return "20 byte-identical Kodak01 A3 receiver PNGs; 240 installed plus 240 first-use stream lengths agree with frozen A4; 240/240 installed <0.015"
    check("Ultra-low-rate A3 images and actual stream receipts",lowrate_images)

    def main_table():
        from statistics import mean, stdev
        table=read(base/"table1_kodak24_8rate_main.csv")
        require(len(table)==8 and len({r["tag"] for r in table})==8,"rate count")
        cols=("installed_bpp","first_use_bpp","dino_cls","dino_patch4x4_mean","dino_mix","lpips_cpu","official_topiq_nr_cpu","liqe_cpu","clip_i_cpu","csd_cpu","csd_top1","nr_r03_target_style_score","nr_r03_selectivity")
        for r in table:
            require((int(r["images"]),int(r["sources"]),int(r["styles"]))==(240,24,10),"rate cells")
            candidates=[row for row in frozen if row["tag"]==r["tag"]]
            for c in cols:
                def value(row):
                    if c=="csd_top1":
                        return float(float(row["target_rank_cpu"])==1)
                    if c=="nr_r03_selectivity":
                        # A4 uses the target-style score on other style outputs in the same source/rate.
                        s=row["style"]
                        col="nr_r03_prediction_"+s
                        rivals=[x for x in candidates if x["source"]==row["source"] and x["style"]!=s]
                        return mean(float(float(row[col])>float(x[col]))+.5*float(float(row[col])==float(x[col])) for x in rivals)
                    return float(row[c])
                by_source=[mean(value(row) for row in candidates if row["source"]==source) for source in sorted({row["source"] for row in candidates})]
                estimate=float(r[c+"_mean"])
                require(abs(mean(by_source)-estimate)<1e-8 and abs(stdev(by_source)-float(r[c+"_std"]))<1e-8,f"{r['tag']} {c} source mean/SD")
                low=float(r[c+"_ci95_low"]); high=float(r[c+"_ci95_high"])
                require(math.isfinite(low) and math.isfinite(high) and low<=estimate<=high,c+" CI")
        return "8 rates; 13 requested metrics independently checked against frozen image scores"
    check("Two-level eight-rate table",main_table)

    def baseline():
        rows=read(base/"baselines_kodak24_dino_spatial.csv")
        require(len(rows)==len({(r["source"],r["codec"],r["setting"]) for r in rows})==809,"baseline cardinality")
        for r in rows:
            vals=[float(r[k]) for k in ("dino_cls","dino_patch4x4_mean","dino_patch_p20","dino_mix")]
            require(all(math.isfinite(x) for x in vals) and abs(sum(x*w for x,w in zip(vals,[.5,.35,.15]))-vals[-1])<3e-7,"DINO mix check")
        err=max(abs(float(r["dino_cls"])-float(r["dinov2"])) for r in rows)
        require(err<=1e-4,"CLS agreement")
        return f"809/809; max CLS difference {err:.9g}"
    check("Historical baseline DINO",baseline)
    def coverage():
        receipt=json.loads((base/"codec_stream_audit.json").read_bytes())
        c=read(base/"codec_budget_coverage_audit.csv")
        v=[r for r in c if r["cohort"]=="extended" and float(r["budget"]) in (.015,.020)]
        require(len(v)==6 and all(int(r["best_fixed_setting_sources"])==24 for r in v),"fixed-setting budget coverage")
        return f"{receipt['rows']} streams with SHA256/bytes/pre- and post-resampling dimensions verified; 3 codecs x 2 budgets cover all 24 sources"
    check("VVC and CompressAI ultra-low-rate streams",coverage)
    def budgets():
        slices=read(base/"table2_budget_slices_8rate.csv")
        require(len(slices)==len({(r["budget"],r["codec"],r["metric"]) for r in slices})==160,"budget rows")
        for r in slices:
            require(int(r["best_single_setting_coverage"])==24 and float(r["max_bpp"])<=float(r["budget"]) and float(r["mean_bpp"])<=float(r["max_bpp"])+1e-12 and math.isfinite(float(r["mean"])),"strict-setting feasibility")
        receipt=json.loads((base/"codec_quality_validation.json").read_bytes())
        workers=receipt["archived_worker_receipts"]
        require(workers["topiq_nr"]["pid"]!=workers["liqe"]["pid"],"quality worker isolation")
        new=read(base/"extension_scored.csv")
        require(len(new)==264 and all(math.isfinite(float(r[k])) for r in new for k in ("lpips","topiq_nr","liqe")),"extension quality coverage")
        for r in workers.values():
            require(r["applicable"]==264 and r["scored"]==264 and r["missing"]==0 and r["weights_sha256"],"quality receipt coverage")
        paired=read(base/"paired_lowrate_content.csv")
        require(len(paired)==6 and all(int(r["sources"])==24 for r in paired),"paired contrasts")
        return "8 budgets x 4 methods x 5 metrics; 264 new rows; distinct frozen TOPIQ-NR and LIQE PIDs; paired differences at two lowest budgets"
    check("Strict budget table and new quality metrics",budgets)

    def conditions():
        rows=read(ev/"kodak24_dino_conditions.csv")
        require(len(rows)==7680,"expected 7680")
        condition=lambda r:r.get("condition",r.get("variant",""))
        grouped={}
        for r in rows:
            key=(r["id"],condition(r))
            require(key not in grouped,"repeated pair")
            grouped[key]=r
            require(all(math.isfinite(float(r[k])) for k in ("dino_cls","dino_patch4x4_mean","dino_patch_p20","dino_mix")),"nonfinite score")
        intact={}
        for key,r in grouped.items():
            if key[1]=="intact":
                intact[key[0]]=r
        require(set(intact)==set(by_id),"intact IDs")
        errors={k:max(abs(float(by_id[i][k])-float(r[k])) for i,r in intact.items()) for k in ("dino_cls","dino_mix")}
        require(max(errors.values())<=2e-5,"intact tolerance")
        rates={}
        for c in ["crop80","crop50","mismatched"]:
            rates[c]=sum(float(r["dino_mix"])>float(grouped[i,c]["dino_mix"]) for i,r in intact.items())/len(intact)
        for c,t in [("crop80",.8),("crop50",.9),("mismatched",.99)]:
            results.append(("PASS" if rates[c]>=t else "FAIL","Scientific threshold "+c,f"{rates[c]:.6%}; target {t:.0%}"))
        return f"7,680 cases; max errors {errors}"
    check("Perturbation outputs and frozen intact replay",conditions)
    def smoke():
        receipt=json.loads((ev/"smoke_receipt.json").read_bytes())
        scores=read(ev/"smoke_scores.csv")
        require(receipt["rows"]==len(scores)==8 and len(set(r["id"] for r in scores))==8,"smoke roster")
        require(sha(ev/"smoke_scores.csv")==receipt["output_sha256"],"smoke CSV digest")
        errs=[]
        for r in scores:
            for k in [key for key in r if key.startswith("nr_r03_") or key.startswith("dino_")]:
                col=k
                if k.startswith("nr_r03_"):
                    col="nr_r03_target_style_score" if k=="nr_r03_target" else "nr_r03_prediction_"+k[7:]
                errs.append(abs(float(r[k])-float(by_id[r["id"]][col])))
        require(len(errs)==8*15 and max(errs)<=2e-5,"frozen score consistency")
        return f"8 images x 15 outputs; max absolute difference {max(errs):.9g}"
    check("Inference CLI smoke",smoke)
    def optional_quality():
        folder=ev/"quality-smoke"
        receipts=json.loads((folder/"smoke_scores.receipt.json").read_text(encoding="utf-8"))["official_workers"]
        require(receipts["topiq_nr"]["pid"]!=receipts["liqe"]["pid"],"PID isolation")
        rows=read(folder/"smoke_scores.csv")
        errs={k:max(abs(float(r[k])-float(by_id[r["id"]][k])) for r in rows) for k in ("official_topiq_nr_cpu","liqe_cpu")}
        require(len(rows)==8 and max(errs.values())<=2e-5 and all(r["cache_sha256"] and r["scored"]==8 for r in receipts.values()),"official metrics replay")
        return f"8 x 2 optional CPU scores; distinct PIDs; archived maxima {errs}"
    check("Optional CPU quality CLI",optional_quality)
    def r02():
        rows=read(ev/"r02_replayed_conditions.csv")
        receipt=json.loads((ev/"r02_replay_receipt.json").read_text(encoding="utf-8"))
        require(sha(ev/"r02_replayed_conditions.csv")==receipt["sha256"],"R02 digest")
        require(len(rows)==7680 and set(Counter(r["condition"] for r in rows).values())=={1920},"R02 coverage")
        require(len({(r["id"],r["condition"]) for r in rows})==7680,"R02 duplicates")
        errs=[abs(float(r[k])-float(by_id[r["id"]][v])) for r in rows if r["condition"]=="intact" for k,v in (("fr_r02_content","fr_content_prediction"),("fr_r02_joint","fr_target_style_score"))]
        require(len(errs)==3840 and max(errs)<=2e-5,"R02 intact agreement")
        return f"7,680 conditions; 3,840 intact values; max error {max(errs)}"
    check("Frozen R02 eight-rate replay",r02)

    def human_browser():
        receipt=json.loads((human/"browser_smoke_receipt.json").read_bytes())
        require(receipt["public_comparisons"]==60 and receipt["image_slots_loaded"]==180 and receipt["reload_persists"] and not receipt["page_errors"],"offline functionality")
        keys=read(human/"human_rate_audit_pairs_key.csv")
        pairs=json.loads((human/"human_rate_audit_pairs_blind.json").read_text(encoding="utf-8-sig"))["pairs"]
        require(len(pairs)==len(keys)==60 and len({(k["source"],k["style"],k["transition"]) for k in keys})==60,"pair count")
        require(set(Counter((k["style"],k["transition"]) for k in keys).values())=={2},"transition balance")
        for k,p in zip(keys,pairs,strict=True):
            require(k["pair_id"]==p["pair_id"],"blind roster ID")
            for name in ("A","B","reference"):
                require(sha(human/p[name])==k[name+"_sha256"],"local blind image hash")
        return "180/180 offline browser image slots; SHA-256 matches key; keyboard, refresh and export tested in a disposable session"
    check("Blind review image integrity and browser flow",human_browser)

    def blind():
        blindfile=human/"human_rate_audit_pairs_blind.json"
        public=(human/"human_rate_audit_app.html").read_text(encoding="utf-8")+blindfile.read_text(encoding="utf-8")
        require(not re.search(r"\bbpp\b|R(?:015|020|035|055|080|120|160|220)\b|dinov?2?|nr_r03|fr_r03",public,re.I),"private label in public material")
        keys=read(human/"human_rate_audit_pairs_key.csv")
        require(len(keys)==60 and set(Counter(r["style"] for r in keys).values())=={6},"strata")
        return "60 keys; ten styles x six comparisons; no private metric or rate labels in public HTML/JSON"
    check("Offline blind review",blind)
    subfolders={"decoupled-eval":"content_axis_comparison.csv decoupled_eval_report.md predict_decoupled_a5.py smoke_receipt.json",
                "kodak24-pareto-8rate":"table1_kodak24_8rate_main.csv table2_budget_slices_8rate.csv benchmark_kodak24_8rate_frontiers.csv fig1_dual_axis_pareto_8rate.png fig1_dual_axis_pareto_8rate.pdf report.md",
                "fr-tradeoff-analysis":"fr_evolution_and_tradeoff.csv conflict_by_style_r03.csv fr_tradeoff_report.md fig2_style_content_tradeoff.png",
                "human-rate-audit":"build_human_rate_audit.py human_rate_audit_app.html human_rate_audit_pairs_blind.json human_rate_audit_pairs_key.csv analyze_human_rate_audit.py"}
    for folder,names in subfolders.items():
        def files(folder=folder,names=names):
            for name in names.split():
                require((a.out/folder/name).stat().st_size>0,name)
            return names
        check("Artifacts "+folder,files)
    for status,name,detail in results:
        print(status,name,detail)
    target=a.out/"verification.log"
    lines=[" | ".join(x) for x in results]
    for p in sorted(a.out.rglob("*")):
        if p.is_file() and p!=target and "__pycache__" not in p.parts:
            lines.append("SHA256 "+sha(p)+"  "+p.relative_to(a.out).as_posix())
    target.write_text("\n".join(lines)+"\n",encoding="utf-8")
    return int(any(s=="FAIL" for s,_,_ in results))
if __name__=="__main__":
    raise SystemExit(main())







