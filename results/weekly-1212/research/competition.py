"""Post hoc competition-set sensitivity. Reads only the public 216 vectors."""
from pathlib import Path
from itertools import product
import csv

HERE = Path(__file__).resolve().parent
ARMS = ("S0","Early","E3")
RATES = ("R120","R160","R220")
TARGETS = ("Oil_Painting","Vector","Origami","Rick_Morty")
SOURCES = ("kodim11","kodim20","kodim15","kodim12","kodim21","kodim22")
CELLS = list(product(SOURCES,TARGETS,RATES))


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def load():
    vectors = {}
    labels = None
    with (HERE.parent/"six/centres.csv").open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            k = r["source"],r["style"],r["tag"],r["arm"]
            require(k not in vectors, ("duplicate",k))
            v = {key[4:]:float(x) for key,x in r.items() if key.startswith("sim_")}
            if labels is None:
                labels = set(v)
            require(labels==set(v) and len(labels)==22 and set(TARGETS)<=labels,k)
            require(all(-1<=x<=1 for x in v.values()),("invalid score",k))
            # No ties in these vectors. Stop instead of silently assigning tied ranks.
            require(len(set(v.values()))==22,("tie",k))
            order = sorted(v,key=v.get,reverse=True)
            target = v[k[1]]
            rival = next(label for label in order if label!=k[1])
            require(target==float(r["target"]) and order[0]==r["winner"] and
                    order.index(k[1])+1==int(r["rank"]) and r["rival"]==rival and
                    abs(target-v[rival]-float(r["margin"]))<1e-12,("22-centre mismatch",k))
            vectors[k] = v
    require(vectors.keys()=={k+(a,) for k in CELLS for a in ARMS},"coverage")
    return vectors,sorted(labels-set(TARGETS))


def hits(vectors, omit):
    require(omit not in TARGETS,omit)
    out = {}
    for k,v in vectors.items():
        require(omit is None or omit in v,k)
        out[k] = v[k[1]]>max(x for label,x in v.items() if label not in (omit,k[1]))
        # Independently check that only a second place behind the omitted winner can change.
        ahead = [label for label,x in v.items() if x>v[k[1]]]
        require(out[k]==(not ahead or ahead==[omit]),k)
    return out


def subsets(panel,scope):
    keys = [k for k in CELLS if scope=="high" or k[2]==scope]
    return {a:{k for k in keys if panel[k+(a,)]} for a in ARMS}


def summarize(base, candidate, scope, omit):
    n = 72 if scope=="high" else 24
    old, new = subsets(base,scope),subsets(candidate,scope)
    require(all(old[a]<=new[a] for a in ARMS),"unexpected loss within arm")
    initial = old["S0"]-old["E3"]
    recovered = sorted(initial & new["E3"])
    lost, gained = new["S0"]-new["E3"],new["E3"]-new["S0"]
    net = len(gained)-len(lost)
    ref = len(old["E3"])-len(old["S0"])
    require(net==len(new["E3"])-len(new["S0"]),scope)
    row = dict(omitted=omit or "none",centres=22 if omit is None else 21,scope=scope,n=n)
    for arm in ARMS:
        row[arm+"_hits"] = len(new[arm])
        row[arm+"_extra_hits"] = len(new[arm]-old[arm])
    row.update(lost=len(lost),gained=len(gained),net=net,delta_pp=100*net/n,
               net_change_vs_full=net-ref,original_losses=len(initial),recovered=len(recovered),
               recovered_sources=" ".join(sorted({k[0] for k in recovered})),
               recovered_cells=" | ".join(" ".join(k) for k in recovered),
               new_losses=len(lost-initial),below_floor="",floor_changed="")
    if scope!="high":
        row["below_floor"] = int(100*net < -3*n)
        row["floor_changed"] = int(row["below_floor"]!=(100*ref < -3*n))
    return row


def main():
    vectors, rivals = load()
    values = [v for scores in vectors.values() for v in scores.values()]
    print("Vectors",len(vectors),"positive",sum(v>0 for v in values),"zero",values.count(0),
          "negative",sum(v<0 for v in values),"ties 0")
    base = hits(vectors,None)
    rows = []
    for label in [None,*rivals]:
        panel = hits(vectors,label)
        block = [summarize(base,panel,s,label) for s in (*RATES,"high")]
        for key in ("n","S0_hits","E3_hits","Early_hits","lost","gained","net","recovered","new_losses"):
            require(sum(r[key] for r in block[:3])==block[-1][key],(label,key))
        rows.extend(block)
        if label is None or any(block[-1][a+"_extra_hits"] for a in ARMS):
            print(label,[(r["scope"],r["S0_hits"],r["Early_hits"],r["E3_hits"],r["net"],r["recovered"]) for r in block])
    require(len(rows)==76 and rows[1]["original_losses"]==3 and rows[3]["original_losses"]==7,"grid")
    print("Individual CSD floor changes",[(r["scope"],r["omitted"]) for r in rows if r["floor_changed"]])
    with (HERE/"competition.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
