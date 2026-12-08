"""Paired strict wins, source-cluster bootstrap intervals and rate gains over frozen Kodak24 IDs."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

DINO=["dino_cls","dino_patch4x4_mean","dino_patch_p20","dino_mix"]
MODELS=["fr_r02_joint","fr_r02_content","fr_r03_joint","fr_r03_content",*DINO]
GROUPS=["intact","crop80","crop50","mismatched"]
RATES=["R015","R020","R035","R055","R080","R120","R160","R220"]

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def save(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True,help="frozen repository including results/A4 and results-fr-r02")
    parser.add_argument("--output",type=Path,default=Path(__file__).parent)
    args=parser.parse_args()
    out=args.output
    a4=args.archive/"results/A4"
    ev=a4/"kodak-final/evaluation"
    full=read(ev/"kodak24_8rate_full_metrics_r03.csv")
    sources=sorted({r["source"] for r in full})
    styles=sorted({r["style"] for r in full})
    shape=(24,10,8)
    identities=[f"{s}-{t}/{sty}" for s in sources for sty in styles for t in RATES]
    dino=read(out/"kodak24_dino_conditions.csv")
    replay=read(out/"r02_replayed_conditions.csv")
    r03=read(ev/"kodak_conditions.csv")
    tables={}
    for rows,keys in [(dino,DINO),(replay,MODELS[:2]),(r03,MODELS[2:4])]:
        index={(r["id"],r["condition"]):r for r in rows}
        assert len(index)==len(rows)==7680
        for m in keys:
            tab={}
            for c in GROUPS:
                entries=[index[(i,c)] for i in identities]
                def value(r):
                    if m=="fr_r03_joint":return r["fr_r03_joint_prediction_"+r["style"]]
                    if m=="fr_r03_content":return r["fr_r03_content_prediction"]
                    return r[m]
                data=np.array([float(value(r)) for r in entries]).reshape(shape)
                assert np.isfinite(data).all()
                tab[c]=data
            tables[m]=tab
    # R02 independent historical controls checked wherever the four-rate archive has the output.
    archived={}; lookup={(r["id"],r["condition"]):r for r in replay}
    for name,condition_col in [("crop-paired.csv","condition"),("kodak-paired.csv","tier")]:
        rows=read(args.archive/"results-fr-r02"/name)
        for condition in dict.fromkeys(r[condition_col] for r in rows):
            if condition=="degraded":continue
            cond="intact" if condition=="matched" else condition
            for field in ["fr_r02_joint","fr_r02_content"]:
                deltas=[]
                for r in rows:
                    if r[condition_col]!=condition:continue
                    k="selected_"+r["id"].split("/")[-1] if field=="fr_r02_joint" else "content_prediction"
                    if k in r:deltas.append(abs(float(r[k])-float(lookup[(r["id"],cond)][field])))
                if deltas:archived[f"{name}/{condition}/{field}"]={"n":len(deltas),"max_abs":max(deltas),"mean_abs":float(np.mean(deltas))}
    (out/"r02_four_rate_archive_check.json").write_text(json.dumps(archived,indent=2),encoding="utf-8")
    rows_by_id={r["id"]:r for r in full}
    gold=np.array([float(rows_by_id[i]["dinov2"]) for i in identities]).reshape(shape)
    samples=np.random.default_rng(20261208).integers(0,24,(10000,24))
    records=[];margins={}
    def record(scope,measure,m,value,kind):
        v=value.reshape(24,-1).mean(axis=1)
        lo,hi=np.quantile(v[samples].mean(axis=1),[.025,.975])
        n=int(value.size)
        records.append(dict(scope=scope,measure=measure,model=m,statistic=kind,n_pairs=n,
                            strict_wins=int(value.sum()) if kind=="proportion" else "",estimate=float(v.mean()),
                            ci_low=float(lo),ci_high=float(hi)))
    for key,data in tables.items():
        intact=data["intact"]
        for c in GROUPS[1:]:
            wins=(intact>data[c])
            record("8_rates","intact_gt_"+c,key,wins,"proportion")
            margins[c,key]=wins.astype(float)
        for label,pairs in [("all",list(combinations(range(8),2))),("adjacent",[(i,i+1) for i in range(7)]),
                            ("R015_R120",[(0,5)]),("R120_R220",[(5,7)])]:
            delta=np.stack([intact[...,j]-intact[...,i] for i,j in pairs],axis=-1)
            g=np.stack([gold[...,j]-gold[...,i] for i,j in pairs],axis=-1)
            assert (g!=0).all(),"Historical ties require explicit source weighting"
            record(label,"higher_rate_scores_higher",key,delta>0,"proportion")
            record(label,"direction_agrees_historical_cls",key,delta*g>0,"proportion")
            record(label,"higher_minus_lower_gain",key,delta,"mean_delta")
    for c in GROUPS[1:]:
        for m in DINO[1:]:
            record("8_rates","paired_strict_win_difference_"+c,m+"_minus_cls",margins[c,m]-margins[c,"dino_cls"],"mean_delta")
    save(out/"content_axis_statistics.csv",records)
    wide=[]
    for scope,measure in dict.fromkeys((r["scope"],r["measure"]) for r in records if r["model"] in MODELS):
        subset=[r for r in records if r["scope"]==scope and r["measure"]==measure]
        item={k:subset[0][k] for k in ("scope","measure","statistic","n_pairs")}
        for r in subset:
            for field in ("estimate","ci_low","ci_high"):
                item[r["model"]+"_"+field]=r[field]
        wide.append(item)
    save(out/"content_axis_comparison.csv",wide)
    def rec(m,metric,scope="8_rates"):
        return next(r for r in records if r["model"]==m and r["scope"]==scope and r["measure"]==metric)
    def pct(r):
        return f'{r["estimate"]:.2%} [{r["ci_low"]:.2%}, {r["ci_high"]:.2%}]'
    targets={"mismatched":.99,"crop50":.9,"crop80":.8}
    lines=["# Kodak24 八档内容轴外部验证","",
           "24 张原照、每张十种目标风格、每个目标八档码率，共 1,920 张接收图。每一行对照使用同一张输出、同一原照和 A4 固定的裁切函数或循环错配参考。","",
           "| 实验 | DINO CLS | 4×4 对应区域余弦 | patch p20 | DINO mix | mix 门槛 |",
           "|---|---:|---:|---:|---:|---|"]
    for c in ["mismatched","crop50","crop80"]:
        row=[pct(rec(m,"intact_gt_"+c)) for m in DINO]
        win=rec("dino_mix","intact_gt_"+c)
        lines.append("| "+" | ".join([c,*row,f'{win["strict_wins"]}/1920，{"通过" if win["estimate"]>=targets[c] else "未达到"} {targets[c]:.0%}'])+" |")
    lines+=["","在 crop80 上，4×4 空间均值与 CLS 的配对胜率差为 "+pct(rec("dino_patch4x4_mean_minus_cls","paired_strict_win_difference_crop80"))+
            "，mix 与 CLS 的配对胜率差为 "+pct(rec("dino_mix_minus_cls","paired_strict_win_difference_crop80"))+"。百分比差按百分点解读。","",
            "### 跨码率判别","","| 配对范围 | 对数 | mix 随码率严格上升 | mix 与历史 CLS 同向 | mix 平均增益 [95% CI] |","|---|---:|---:|---:|---:|"]
    for scope in ("all","adjacent","R015_R120","R120_R220"):
        w=rec("dino_mix","higher_rate_scores_higher",scope);v=rec("dino_mix","higher_minus_lower_gain",scope)
        lines.append(f'| {scope} | {w["n_pairs"]} | {pct(w)} | {pct(rec("dino_mix","direction_agrees_historical_cls",scope))} | {v["estimate"]:.4f} [{v["ci_low"]:.4f}, {v["ci_high"]:.4f}] |')
    lines+=["","每个条件内把每个源的十风格和全部指定码率组合等权平均，以源为单位成对重抽 10,000 次（种子 20261208，百分位区间）。严格胜率将平局计零。全组合每个源和风格共 28 对，相邻组合 7 对。历史 CLS 是方向参照，与由同一骨干构成的空间分相关，方向一致率仅作描述。","",
            "### 同口径 FR 和风格轴对照","","| 模型 | crop80 | crop50 | 错配 | 高低码率方向与历史 CLS 一致 |",
            "|---|---:|---:|---:|---:|"]
    for m in MODELS:
        lines.append("| "+" | ".join([m,*[pct(rec(m,"intact_gt_"+c)) for c in ("crop80","crop50","mismatched")],pct(rec(m,"direction_agrees_historical_cls","all"))])+" |")
    nr=json.loads((a4/"phase1-topiq-r03/phase13/runs/nr-256-main10-narrow-s20261120/dev_report.json").read_text(encoding="utf-8-sig"))
    lines+=["","R03 分直接读取 A4 条件归档。R02 历史裁切表只覆盖旧四档，且没有记录裁切内容头；本轮用已冻结的基座、校准系数和内容头前向重放了完整八档，在完整图上与 A3 逐图对照，并将可用四档扰动逐行与旧文件核对。数值差见 [R02 重放回执](r02_replay_receipt.json) 和 [旧四档独立校验](r02_four_rate_archive_check.json)。","",
            f"部署用 NR R03（种子 20261120）在 Omni 开发集上的十画像宏平均 SRCC 为 {nr['dev']['macro']['srcc']:.5f}；配置的三个种子均值为 0.88854。A4 冻结验证中的 17,280 对跨风格比较胜率为 95.16%（打平记半胜）。","",
            "Kodak24 的轻度中心裁切常与完整图获得相近甚至更高的匹配度。按源、风格和码率拆分的结果见 [裁切胜率明细](crop_sensitivity_by_group.csv)。Omni dev 同一分数在 crop80 有 406/429 对完整图胜出（94.64%）。两个数据集使用相同模型；检测到的差异本身不能确定由场景内容、生成模型或中心裁切预处理中的哪一项引起。[Omni dev 对照](omni_dev_content_axis.csv)","",
            "冻结 helper 使用官方慢速处理器、短边缩放、224 中心裁切及 ImageNet 归一化，FP32 推理。预检发现镜像默认 transformers 5.2.0 超过历史容差，正式结果使用 A4 原版 transformers 4.37.2。混合权重固定为 0.50 CLS、0.35 空间均值、0.15 patch p20。完整图 1,920 条与 A4 空间归档逐条复核。[完整图误差与权重 SHA](conditions_receipt.json)","",
            "独立入口示例：","", "```bash","python -B predict_decoupled_a5.py --input images.csv --asset-root /path/to/images --output scores.csv --config cloud_paths.json","```","",
            "示例配置映射原有 A4 源码、权重与 Kodak 资产；迁移时更新这些路径，保留冻结字节。输入 CSV 必须包含 image、reference、style 三列，id 可选。设置 --with-official-quality 时，从配置 liqe_weights 目录读取两个权重文件，分别启动 TOPIQ-NR 与 LIQE 官方 CPU 进程，并将 PID、协议与缓存摘要写入输出旁的 receipt.json。基础入口已用覆盖八档的八图核验。[八图回执](smoke_receipt.json)"]
    r02=json.loads((out/"r02_replay_receipt.json").read_text(encoding="utf-8"))
    lines+=["",f"R02 与 A3 完整图对照的最大绝对误差分别为联合分 {r02['intact_max_abs']['fr_r02_joint']:.3g}、内容分 {r02['intact_max_abs']['fr_r02_content']:.3g}。另一个独立存档的旧四档扰动表在可复核字段的最大逐图差为 {max(v['max_abs'] for v in archived.values()):.6f}。表中的 R02 均使用同一次八档重放的结果。"]
    qdir=out/"quality-smoke"
    if (qdir/"smoke_scores.receipt.json").exists():
        qr=json.loads((qdir/"smoke_scores.receipt.json").read_text(encoding="utf-8"))["official_workers"]
        qrows=read(qdir/"smoke_scores.csv")
        assert len(qrows)==8 and all(qr[k]["inferences"]==8 and qr[k]["missing"]==0 for k in ["topiq_nr","liqe"])
        qerrors={k:max(abs(float(r[k])-float(rows_by_id[r["id"]][k])) for r in qrows) for k in ("official_topiq_nr_cpu","liqe_cpu")}
        lines+=["",f"带官方质量开关的八图复跑也已完成。TOPIQ-NR、LIQE 分别使用 PID {qr['topiq_nr']['pid']} 和 {qr['liqe']['pid']}，各完成 8 次新推理。相对 A4 CPU 归档，最大绝对差分别为 {qerrors['official_topiq_nr_cpu']:.3g} 和 {qerrors['liqe_cpu']:.3g}。[质量分及缓存回执](quality-smoke/smoke_scores.receipt.json)"]
    lines+=["","[完整环境、路径与复跑命令](REPRODUCE.md)"]
    (out/"decoupled_eval_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
if __name__=="__main__":
    main()

