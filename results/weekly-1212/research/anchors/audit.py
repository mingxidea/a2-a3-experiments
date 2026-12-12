"""Reference-level cosine separation. No model, image or centre vectors required."""
import argparse
import csv
import io
import math
import re
import sys
from itertools import combinations, product
from pathlib import Path
from statistics import median

SCHEMA = Path(__file__).resolve().parents[2] / "six" / "centres.csv"
TIE_TOL = 1e-12
FIELDS = ("style", "n_anchors", "n_within_pairs", "within_median",
          "strongest_rivals", "n_tied_rivals", "max_cross_median", "gap")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def class_names(header):
    # Only read the public header. Its similarity values are never observations.
    labels = [h[4:] for h in header if h.startswith("sim_")]
    require(len(labels) == len(set(labels)) == 22 and
            all(re.fullmatch("[A-Za-z0-9_]+", s) for s in labels),
            "中心表必须有 22 个不同的有效 sim_ 类别列")
    return labels


def parse(stream, labels):
    require(len(labels) == len(set(labels)) >= 2, "至少需要两个不同类别")
    reader = csv.reader(stream, strict=True)
    header = next(reader, [])
    d = len(header) - 2
    require(d >= 1 and header == ["style", "anchor_id"] + [f"x{i}" for i in range(d)],
            "列名和顺序必须是 style,anchor_id,x0,x1,...，坐标从 0 连续编号")
    groups = {s: [] for s in labels}
    ids, vectors = set(), set()
    for row in reader:
        loc = f"第 {reader.line_num} 行"
        require(len(row) == len(header), loc + "列数不符")
        style, ident = row[:2]
        require(style in groups, loc + "类别未知或为空")
        require(ident and ident.strip() == ident and ident.isprintable(), loc + "编号无效")
        require(ident not in ids, loc + "编号重复")
        try:
            raw = tuple(float(v) for v in row[2:])
        except (ValueError, OverflowError):
            raise ValueError(loc + "坐标必须为数字") from None
        require(all(map(math.isfinite, raw)), loc + "坐标非有限")
        scale = max(map(abs, raw))
        require(scale > 0, loc + "向量范数为零")
        require(raw not in vectors, loc + "原始向量重复")
        # Scale before computing the norm to protect finite very small/large inputs.
        scaled = tuple(x / scale for x in raw)
        norm = math.sqrt(math.fsum(x*x for x in scaled))
        groups[style].append(tuple(x / norm for x in scaled))
        vectors.add(raw)
        ids.add(ident)
    missing = [s for s, g in groups.items() if not g]
    require(not missing, "缺少类别 " + ", ".join(missing))
    small = [s for s, g in groups.items() if len(g) < 2]
    require(not small, "以下类别不足两张图 " + ", ".join(small))
    return groups


def pair_median(pairs):
    def cosine(a, b):
        return min(1.0, max(-1.0, math.fsum(x*y for x, y in zip(a, b))))
    return median(cosine(a, b) for a, b in pairs)


def audit(groups):
    cross = {s: {} for s in groups}
    for a, b in combinations(groups, 2):
        cross[a][b] = cross[b][a] = pair_median(product(groups[a], groups[b]))
    for s, points in groups.items():
        n = len(points)
        within = pair_median(combinations(points, 2))
        best = max(cross[s].values())
        rivals = sorted(t for t, value in cross[s].items() if best - value <= TIE_TOL)
        yield (s, n, n*(n-1)//2, within, "|".join(rivals), len(rivals), best, within-best)


def run(stream, labels, out):
    rows = list(audit(parse(stream, labels)))
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(rows)


def self_test():
    # Nothing in this test is derived from a project file.
    head = "style,anchor_id,x0,x1\n"
    txt = head + "A,a,1,0\nA,b,4,3\nB,c,-1,0\nB,d,-4,-3\nC,e,0,1\nC,f,0,-1\n"

    def trial(text, names="ABC"):
        out = io.StringIO()
        run(io.StringIO(text), names, out)
        return {r["style"]: r for r in csv.DictReader(io.StringIO(out.getvalue()))}

    result = trial(txt)
    require(math.isclose(float(result["A"]["gap"]), 0.8), "正差")
    require(float(result["C"]["gap"]) == -1.0 and result["C"]["strongest_rivals"] == "A|B"
            and result["C"]["n_tied_rivals"] == "2", "负差与并列")
    ab = trial(txt.split("C,e")[0], "AB")
    require(math.isclose(float(ab["A"]["max_cross_median"]), -0.9) and
            math.isclose(float(ab["A"]["gap"]), 1.7), "负跨类中位数")
    zero = trial("style,anchor_id,x0,x1,x2\nA,a,1,0,0\nA,b,0,1,0\nB,c,0,0,1\nB,d,0,0,-1\n", "AB")
    require(float(zero["A"]["gap"]) == 0, "零差")
    uneven = trial(head+"A,a,1,0\nA,b,0,1\nA,c,-1,0\nB,d,0,-1\nB,e,3,4\n", "AB")
    require(uneven["A"]["n_within_pairs"]=="3" and float(uneven["A"]["within_median"])==0
            and float(uneven["A"]["max_cross_median"])==0, "不同组大小与偶数中位数")
    require(trial(txt.replace(",1,0\n",",1e300,0\n").replace(",-1,0\n",",-1e-300,0\n")) == result,
            "极端有限坐标")
    require(trial(head+"".join(reversed(txt[len(head):].splitlines(True))))==result, "行序不变性")
    bad = [txt.replace("x1", "x2"), txt.replace("anchor_id", "id"), txt.replace("x0", "x1"),
           txt.replace("C,", "D,"), txt.replace("C,e", "C,a"), txt.replace("C,e", "C,"),
           txt.replace("C,e,0,1","C,e,1,0"), txt.replace("C,e,0,1","C,e,0"),
           txt.replace("C,e,0,1","C,e,0,0"), txt.split("C,e")[0], txt.split("C,f")[0], head, ""]
    bad.extend(txt.replace("C,e,0,1", "C,e,0,"+v) for v in ["NaN","inf","-inf","?", ""])
    for case in bad:
        try:
            trial(case)
        except ValueError:
            continue
        raise RuntimeError("无效输入未被拒绝")
    labels = [f"sim_Class{i}" for i in range(22)]
    require(len(class_names(labels)) == 22, "测试类别数")
    for op in (lambda: trial(txt,"A"), lambda: trial(txt,"ABCX"),
               lambda: class_names(labels[:-1]), lambda: class_names(labels[:-1]+labels[:1])):
        try:
            op()
        except ValueError:
            continue
        raise RuntimeError("错误类别清单未被拒绝")
    print("内存自测通过。未读取项目向量，未输出合成结果。")


def main():
    cli = argparse.ArgumentParser(description="按原始风格参考图计算类内与跨类余弦中位数差。")
    options = cli.add_mutually_exclusive_group(required=True)
    options.add_argument("--self-test", action="store_true", help="仅做内存自测")
    options.add_argument("--input", type=Path, metavar="CSV", help="逐图、去标识、每图一行的原始向量表")
    args = cli.parse_args()
    if args.self_test:
        self_test()
        return
    try:
        with SCHEMA.open(encoding="utf-8-sig", newline="") as stream:
            labels = class_names(next(csv.reader(stream, strict=True), []))
        with args.input.open(encoding="utf-8-sig", newline="") as stream:
            run(stream, labels, sys.stdout)
    except OSError:
        cli.error("无法读取类别表或输入表，请检查文件和权限")
    except (UnicodeError, csv.Error):
        cli.error("输入必须是有效 UTF-8 CSV")
    except ValueError as err:
        cli.error(str(err))


if __name__ == "__main__":
    main()
