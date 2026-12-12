"""Recompute the public five-rate summary from the two CSVs, using the standard library."""
import csv
import math
import random
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ARMS = ("S0", "Early", "E3")
SOURCES = ("kodim11", "kodim20", "kodim15", "kodim12", "kodim21", "kodim22")
STYLES = ("Oil_Painting", "Vector", "Origami", "Rick_Morty")
TAGS = ("R015", "R055", "R120", "R160", "R220")
HIGH = TAGS[-3:]
P, D, L = "psnr_db", "dino_mix", "lpips_cpu"
R, C = "nr_r03_target_style_score", "csd_top1"
GUARDS = {R:-.02, C:-.03, "official_topiq_nr_cpu":-.02, "liqe_cpu":-.15}


def require(test, message):
    if not test:
        raise ValueError(message)


def load(name, tags):
    table = {}
    with (HERE/name).open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            k = tuple(r[field] for field in ("arm","source","style","tag"))
            require(k not in table, (name, "duplicate", k))
            for field in r:
                if field not in ("arm","source","style","tag","winner","rival"):
                    r[field] = float(r[field])
                    require(math.isfinite(r[field]), (k, field))
            table[k] = r
    require(table.keys()==set(product(ARMS,SOURCES,STYLES,tags)), (name,"coverage"))
    return table


def audit(scores, centres):
    for k,r in scores.items():
        require(r[C] in (0,1), (k,C))
        for prefix in ("installed","first_use"):
            n, p = r[prefix+"_bytes"], r[prefix+"_bpp"]
            base = scores[("S0",)+k[1:]]
            require(0<n and n.is_integer() and abs(p-n*8/393216)<1e-12, k)
            require(n==base[prefix+"_bytes"] and p==base[prefix+"_bpp"], k)
        require(r["first_use_bytes"]>=r["installed_bytes"], k)
    labels = None
    for k,r in centres.items():
        sim = {f[4:]:v for f,v in r.items() if f.startswith("sim_")}
        if labels is None:
            labels = set(sim)
        require(set(sim)==labels and len(sim)==22 and all(-1<=v<=1 for v in sim.values()), k)
        y = k[2]
        rival = max((j for j in sim if j!=y),key=sim.get)
        rank = 1+sum(v>sim[y] for v in sim.values())
        require(sim[y]==r["target"] and rank==r["rank"] and max(sim,key=sim.get)==r["winner"], k)
        require(rival==r["rival"] and abs(sim[y]-sim[rival]-r["margin"])<1e-12, k)
        require((rank==1)==scores[k][C], k)


def main():
    scores = load("scores.csv",TAGS)
    centres = load("centres.csv",HIGH)
    audit(scores,centres)

    def avg(arm,m,tags,src=SOURCES):
        return mean(scores[arm,s,y,t][m] for s,y,t in product(src,STYLES,tags))

    def gain(tag,m=P,src=SOURCES):
        return avg("E3",m,[tag],src)-avg("Early",m,[tag],src)

    print("五档结果，PSNR 单位 dB，命中数分母为 24")
    print("档位  安装bpp 首用bpp    PSNR(S0 Early E3)      E3−Early  CSD(S0 Early E3)")
    for tag in TAGS:
        rates = [avg("S0",f,[tag]) for f in ("installed_bpp","first_use_bpp")]
        psnr = [avg(a,P,[tag]) for a in ARMS]
        hits = [round(24*avg(a,C,[tag])) for a in ARMS]
        print(tag,*(f"{v:.6f}" for v in rates),*(f"{v:.3f}" for v in psnr),
              f"   {gain(tag):+.3f}    ",*hits)
    high = [gain("R220",P,[s]) for s in SOURCES]
    loo = [mean(high[:i]+high[i+1:]) for i in range(len(high))]
    print("\n逐源 E3−Early PSNR，末列为去掉该源后的 R220 均值")
    print("源",*TAGS,"剔除后")
    for s,other in zip(SOURCES,loo):
        print(s,*(f"{gain(t,P,[s]):+.3f}" for t in TAGS),f"{other:+.3f}")
    rng = random.Random(1212)
    draws = sorted(sum(rng.choices(high,k=6))/6 for _ in range(10000))
    print(f"R220 源级配对重采样探索区间 [{draws[249]:+.3f}, {draws[9749]:+.3f}]")
    checks = [mean(high)>0, sum(v>0 for v in high)>=4, min(loo)>0]
    for m,sign in [(P,1),(D,1),(L,-1)]:
        d = sign*(gain("R220",m)-gain("R015",m))
        checks.append(d>0)
        print(m,"端点改善幅度差",f"{d:+.5f}")
    print("保真判据", "通过" if all(checks) else "未通过")
    print("\n风格与画质，E3−S0 均值差及下限，CSD 为比例差")
    for scope in ["all",*HIGH]:
        tags = TAGS if scope=="all" else [scope]
        for m,floor in GUARDS.items():
            if scope!="all" and m not in (C,R):
                continue
            d = avg("E3",m,tags)-avg("S0",m,tags)
            checks.append(d>=floor)
            print(scope,m,f"{d:+.5f}",floor,"通过" if d>=floor else "越界")
    print("五档判定", "通过" if all(checks) else "停止")

    keys = list(product(SOURCES,STYLES,HIGH))

    def delta(k,base,m):
        return scores[("E3",)+k][m]-scores[(base,)+k][m]

    lost = [k for k in keys if delta(k,"S0",C)<0]
    gained = [k for k in keys if delta(k,"S0",C)>0]
    print("\n丢失格，目标名次与分差按 S0、Early、E3 顺序，末两列为 E3−S0 目标及最强对手相似度差")
    for k in lost:
        a,b,c = [centres[(arm,)+k] for arm in ARMS]
        print(*k,c["winner"],*(f"{int(r['rank'])}({r['margin']:+.5f})" for r in (a,b,c)),
              f"{c['target']-a['target']:+.5f}",f"{c['sim_'+c['rival']]-a['sim_'+a['rival']]:+.5f}")
    print("E3 丢失时的首位风格", dict(Counter(centres[("E3",)+k]["winner"] for k in lost)))
    print("其中 Early 命中",sum(int(scores[("Early",)+k][C]) for k in lost))
    print("\n组别 对照 格数 PSNR上升 DINO_mix上升 LPIPS下降 三项同时改善")
    for label,block in [("全部",keys),("丢失",lost),("新增",gained)]:
        for arm in ("S0","Early"):
            wins = [(delta(k,arm,P)>0,delta(k,arm,D)>0,delta(k,arm,L)<0) for k in block]
            print(label,arm,len(block),*(sum(x[i] for x in wins) for i in range(3)),sum(map(all,wins)))


if __name__=="__main__":
    main()
