import csv
from itertools import product
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib import font_manager

OUTPUT = Path(__file__).resolve().parent
DATA = OUTPUT.parent
RATES = "R005 R0075 R010 R015 R020 R035 R055 R080 R120 R160 R220".split()


def read_scores(path):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = tuple(row[field] for field in ("source", "tag", "style"))
            if key in rows:
                raise ValueError(f"Duplicate key in {path}: {key}")
            rows[key] = row
    return rows


early = read_scores(DATA / "route-a-holdout-early-scores.csv")
s0 = read_scores(DATA / "route-a-holdout-s0-scores.csv")
e3 = read_scores(DATA / "frozen-scores/holdout/E3_style_preserving_boost/scores.csv")
assert early.keys() == s0.keys() == e3.keys()
for key in early:
    hashes = {table[key]["input_sha256"] for table in (early, s0, e3)}
    if len(hashes) != 1 or not next(iter(hashes)):
        raise ValueError(f"Packet hash mismatch at {key}")

sources = sorted({source for source, _, _ in e3})
styles = sorted({style for _, _, style in e3})
assert len(sources) == 3 and len(styles) == 4
assert set(e3) == set(product(sources, [*RATES, "R_text"], styles))
print(f"Matched {len(e3)} packet hashes, plotted {len(sources) * len(RATES) * len(styles)} cases")
panels = []
for baseline, metric in [(early, "psnr_db"), (s0, "nr_r03_target_style_score")]:
    panels.append([
        mean(float(e3[key][metric]) - float(baseline[key][metric])
             for key in e3 if key[1] == rate)
        for rate in RATES
    ])
print(*panels, sep="\n")

font = Path("C:/Windows/Fonts/msyh.ttc")
if font.exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
plt.rcParams.update({"font.size": 12, "axes.unicode_minus": False, "text.color": "#243344"})

fig, axs = plt.subplots(2, 1, figsize=(10.8, 6.35), sharex=True)
fig.subplots_adjust(left=.093, right=.968, top=.77, bottom=.19, hspace=.56)
fig.text(.093, .946, "E3 在留出集上的保真收益与风格变化", fontsize=23, weight="bold")
fig.text(.093, .883, "三个留出源图 · 四种风格 · 每档 12 个同码包配对的均值", fontsize=12, color="#526478")

titles = ["A   E3 相对 Early 的 PSNR 差（dB）", "B   E3 相对 S0 的 R03 目标风格分差"]
colors = ["#247b86", "#a74f33"]
x = list(range(len(RATES)))
for ax, values, title, color in zip(axs, panels, titles, colors):
    ax.set_title(title, loc="left", fontsize=14, pad=10, weight="bold")
    ax.bar(x, values, color=color, width=.57, zorder=3)
    ax.axhline(0, color="#526478", lw=1, zorder=2)
    ax.grid(axis="y", color="#e2e8ef", linewidth=.8)
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=7, labelcolor="#415769")
    ax.set_xlim(-.6, 11)
axs[0].set_ylim(-.22, 1.56)
axs[0].set_yticks([0, .5, 1.0, 1.5])
axs[1].set_ylim(-.100, .025)
axs[1].set_yticks([-.08, -.06, -.04, -.02, 0], ["−0.08", "−0.06", "−0.04", "−0.02", "0"])
axs[1].axhline(-.02, color="#627589", ls=(0, (4, 3)), lw=1.15, zorder=4)
axs[0].text(10, panels[0][-1] + .077, f"{panels[0][-1]:+.3f} dB", color=colors[0], weight="bold", ha="center")
axs[1].text(10, panels[1][-1] - .006, f"{panels[1][-1]:+.3f}".replace("-", "−"), color=colors[1], weight="bold", ha="center", va="top")
axs[1].set_xticks(x, RATES)
axs[1].set_xlabel("视觉码率档位（排除 R_text）", labelpad=9)
fig.text(.093, .044, "虚线 −0.02 为总体允许下降幅度，仅供参照。各档结果为事后描述。", color="#526478")
fig.savefig(OUTPUT / "holdout-e3-by-rate.png", dpi=240, facecolor="white")

