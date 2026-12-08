#!/usr/bin/env python3
"""
make_montage.py
---------------
Publication plate: Kodak24 (kodim03, kodim23) low-rate comparison.
A3R4/A3R3 style-transfer containers vs conventional codecs, Vector style fixed.

2 rows (sources) x 8 columns (methods).  300 dpi, CPU/matplotlib only.

Regenerate with:
    /root/a6/tables/venv/bin/python /root/a6/figures/make_montage.py
"""

import csv
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import matplotlib
matplotlib.use("Agg")          # offscreen only: never touches a GPU or display
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

# --------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------
ROOT      = "/root/a6"
FIGDIR    = f"{ROOT}/figures"
OUT_PNG   = f"{FIGDIR}/fig_kodim03_kodim23_005_vs_baselines.png"
OUT_JS    = f"{FIGDIR}/montage_receipt.json"

REF_DIR   = f"{ROOT}/work/reference"
A3R4_DIR  = f"{ROOT}/work/ultralow/out"
ROWS_JSON = f"{ROOT}/work/ultralow/rows.json"
A3R3_ROOT = "/root/cloud-storage/A3-kodak24-lowrate-20261205/results"
VTM_CSV   = f"{ROOT}/baselines/vtm/baselines_vtm_ultralow.csv"
LEARN_CSV = f"{ROOT}/baselines/learned/baselines_learned_ultralow.csv"

SOURCES = ["kodim03", "kodim23"]
STYLE   = "Vector"
NPIX    = 768 * 512

# --------------------------------------------------------------------------
# design tokens  (Okabe-Ito palette: colour-blind safe)
# --------------------------------------------------------------------------
C_INK   = "#1A1A1A"
C_SOFT  = "#4D4D4D"
C_A3    = "#0072B2"    # blue        -> A3 style-transfer family
C_CONV  = "#D55E00"    # vermillion  -> conventional reconstruction family
TINT_A  = 0.075        # alpha of the group tint

COLUMNS = [
    dict(key="orig",   label="Original",         group="none"),
    dict(key="R_text", label="A3R4 \u00b7 R_text", group="a3"),
    dict(key="R005",   label="A3R4 \u00b7 R005", group="a3"),
    dict(key="R010",   label="A3R4 \u00b7 R010", group="a3"),
    dict(key="R015",   label="A3R3 \u00b7 R015", group="a3"),
    dict(key="vtm",    label="VTM 4:4:4",        group="conv"),
    dict(key="mbt",    label="MBT2018",          group="conv"),
    dict(key="cheng",  label="Cheng2020-anchor", group="conv"),
]

SUB_TITLE = ("A3 delivers a target-style transfer of the photograph; the conventional "
             "codecs reconstruct the photograph itself, at a comparable budget")

TITLE = ("Kodak24 low-rate plate \u2014 A3 style transfer vs conventional codecs "
         "(Vector style)")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def caption_line2(key, rec):
    """Second caption line.  Original has no bit budget, so it states the raster."""
    if rec.get("bpp") is None:
        return f"source \u00b7 {rec['width']}\u00d7{rec['height']} px"
    return f"{rec['bpp']:.5f} bpp / {rec['nbytes']} B"


# --------------------------------------------------------------------------
# metadata  (every caption number is read from a file, never hard-coded)
# --------------------------------------------------------------------------
def load_metadata():
    rows = json.load(open(ROWS_JSON, encoding="utf-8"))
    a3r4 = {}
    for r in rows:
        if r.get("style") == STYLE:
            a3r4[(r["source"], r["tag"])] = r

    vtm = {}
    for r in read_csv(VTM_CSV):
        if r.get("setting") == "u64_qp42":
            vtm[r["source"]] = r

    learned = {}
    for r in read_csv(LEARN_CSV):
        if r.get("setting") == "u64_q1":
            learned[(r["source"], r["base_codec"])] = r

    meta = {}
    for s in SOURCES:
        d = {}

        # ---- col 1 : original --------------------------------------------
        p = f"{REF_DIR}/{s}.png"
        d["orig"] = dict(path=p, bpp=None, nbytes=None,
                         prov=f"{os.path.basename(p)} (source image, figure column 1)")

        # ---- cols 2-4 : A3R4 style-transfer tags -------------------------
        for tag in ("R_text", "R005", "R010"):
            p = f"{A3R4_DIR}/{s}-{tag}/Vector.png"
            r = a3r4[(s, tag)]
            d[tag] = dict(path=p,
                          bpp=float(r["installed_bpp"]),
                          nbytes=int(float(r["installed_bytes"])),
                          prov=(f"rows.json -> row(source={s}, style={STYLE}, tag={tag}) "
                                f"-> columns installed_bpp / installed_bytes"))

        # ---- col 5 : R015, previous A3R3 container -----------------------
        p = f"{A3R3_ROOT}/render/out/{s}-R015/Vector.png"
        cb = f"{A3R3_ROOT}/fit/{s}-R015/content.bin"
        n_content = os.path.getsize(cb)
        installed = n_content + 11          # 11-byte container header
        d["R015"] = dict(path=p,
                         bpp=8.0 * installed / NPIX,
                         nbytes=installed,
                         content_bin=cb,
                         content_bin_bytes=n_content,
                         prov=(f"computed 8*(len(content.bin)+11)/(768*512) from "
                               f"results/fit/{s}-R015/content.bin ({n_content} B) "
                               f"-> {installed} B installed"))

        # ---- cols 6-8 : conventional codecs ------------------------------
        p = f"{ROOT}/baselines/vtm/assets/u64_qp42/{s}.png"
        r = vtm[s]
        d["vtm"] = dict(path=p, bpp=float(r["bpp"]),
                        nbytes=int(float(r["bitstream_bytes"])),
                        prov=(f"baselines_vtm_ultralow.csv -> row(source={s}, "
                              f"setting=u64_qp42) -> columns bpp / bitstream_bytes"))

        for key, codec in (("mbt", "mbt2018"), ("cheng", "cheng2020-anchor")):
            p = f"{ROOT}/baselines/learned/assets/{codec}/u64_q1/{s}.png"
            r = learned[(s, codec)]
            d[key] = dict(path=p, bpp=float(r["bpp"]),
                          nbytes=int(float(r["bitstream_bytes"])),
                          prov=(f"baselines_learned_ultralow.csv -> row(source={s}, "
                                f"base_codec={codec}, setting=u64_q1) "
                                f"-> columns bpp / bitstream_bytes"))
        meta[s] = d
    return meta


# --------------------------------------------------------------------------
# figure
# --------------------------------------------------------------------------
def build(meta):
    # ---- geometry, in inches ---------------------------------------------
    FIG_W, FIG_H = 11.40, 3.92
    MARGIN_L, MARGIN_R = 0.10, 0.10
    ROWLAB_W = 0.62
    COL_GAP  = 0.075
    NCOL     = len(COLUMNS)

    img_w = (FIG_W - MARGIN_L - MARGIN_R - ROWLAB_W - COL_GAP * (NCOL - 1)) / NCOL

    # native aspect per row (rows may differ in orientation)
    for s in SOURCES:
        for c in COLUMNS:
            im = Image.open(meta[s][c["key"]]["path"])
            meta[s][c["key"]]["width"], meta[s][c["key"]]["height"] = im.size
        w0 = meta[s]["orig"]["width"]
        h0 = meta[s]["orig"]["height"]
        for c in COLUMNS:
            r = meta[s][c["key"]]
            assert (r["width"], r["height"]) == (w0, h0), \
                f"raster mismatch {s}/{c['key']}"
        meta[s]["_aspect"] = h0 / w0

    img_h = {s: img_w * meta[s]["_aspect"] for s in SOURCES}

    CAP_NAME_OFF = 0.052
    CAP_BPP_OFF  = 0.166
    CAP_BLOCK    = 0.235

    B_TOP, B_TITLE, B_SUB = 0.10, 0.30, 0.28
    B_GAP_SUB, B_HEADER = 0.14, 0.24
    B_ROWGAP, B_FOOT, B_BOTTOM = 0.15, 0.26, 0.05

    row_block = {s: img_h[s] + CAP_NAME_OFF + CAP_BLOCK for s in SOURCES}
    need_h = (B_TOP + B_TITLE + B_SUB + B_GAP_SUB + B_HEADER
              + sum(row_block.values()) + B_ROWGAP + B_FOOT + B_BOTTOM)
    FIG_H = max(FIG_H, need_h)

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor="white")
    fig.patch.set_facecolor("white")

    # inch -> figure fraction
    fx = lambda x: x / FIG_W
    fy = lambda y: y / FIG_H
    fw = lambda w: w / FIG_W
    fh = lambda h: h / FIG_H

    # ---- column x positions ----------------------------------------------
    x0 = MARGIN_L + ROWLAB_W
    col_x = [x0 + k * (img_w + COL_GAP) for k in range(NCOL)]

    # ---- vertical cursor, from the top -----------------------------------
    y = FIG_H - B_TOP
    y_title = y - B_TITLE * 0.58
    y -= B_TITLE
    y_sub = y - B_SUB * 0.50
    y -= B_SUB
    y -= B_GAP_SUB
    y_header = y - B_HEADER * 0.55
    y -= B_HEADER

    row_top = {}
    for s in SOURCES:
        row_top[s] = y
        y -= row_block[s]
        if s == SOURCES[0]:
            y -= B_ROWGAP
    y_foot = y - B_FOOT * 0.55

    # ---- group tint blocks -----------------------------------------------
    def span(group):
        ks = [i for i, c in enumerate(COLUMNS) if c["group"] == group]
        return col_x[min(ks)], col_x[max(ks)] + img_w

    blk_top = y_header + B_HEADER * 0.90
    last = SOURCES[-1]
    # a 7.3 pt line occupies ~0.101 in below its va="top" anchor; clear it by ~0.02 in
    blk_bot = row_top[last] - img_h[last] - (CAP_BPP_OFF + 0.122)

    for grp, colour in (("a3", C_A3), ("conv", C_CONV)):
        gx0, gx1 = span(grp)
        fig.add_artist(Rectangle((fx(gx0), fy(blk_bot)), fw(gx1 - gx0), fh(blk_top - blk_bot),
                                 transform=fig.transFigure, facecolor=colour,
                                 edgecolor="none", alpha=TINT_A, zorder=0))
        # thin top rule for the group
        fig.add_artist(Line2D([fx(gx0), fx(gx1)], [fy(blk_top), fy(blk_top)],
                              transform=fig.transFigure, color=colour,
                              linewidth=1.3, solid_capstyle="butt", zorder=5))

    # ---- titles -----------------------------------------------------------
    fig.text(fx(FIG_W / 2), fy(y_title), TITLE, ha="center", va="center",
             fontsize=14.5, fontweight="bold", color=C_INK, zorder=6)
    fig.text(fx(FIG_W / 2), fy(y_sub), SUB_TITLE, ha="center", va="center",
             fontsize=8.9, style="italic", color=C_SOFT, zorder=6)

    # ---- group headers ----------------------------------------------------
    for grp, colour, txt in (
            ("a3",   C_A3,
             "A3 low-rate containers \u2014 target-style transfer  (cols 2\u20135)"),
            ("conv", C_CONV,
             "Conventional codecs \u2014 reconstruction  (cols 6\u20138)")):
        gx0, gx1 = span(grp)
        cx = 0.5 * (gx0 + gx1)
        fig.add_artist(Rectangle((fx(cx - 0.062), fy(y_header - 0.0075)), fw(0.020), fh(0.019),
                                 transform=fig.transFigure, facecolor=colour,
                                 edgecolor="none", zorder=6))
        fig.text(fx(cx + 0.004), fy(y_header), txt, ha="center", va="center",
                 fontsize=8.6, fontweight="bold", color=colour, zorder=6)

    fig.text(fx(col_x[0] + img_w / 2), fy(y_header), "Reference", ha="center", va="center",
             fontsize=8.6, fontweight="bold", color="#595959", zorder=6)

    # ---- panels -----------------------------------------------------------
    draw_items = []
    for s in SOURCES:
        top = row_top[s]
        for k, c in enumerate(COLUMNS):
            rec = meta[s][c["key"]]
            ax = fig.add_axes([fx(col_x[k]), fy(top - img_h[s]), fw(img_w), fh(img_h[s])],
                              zorder=2)
            img = Image.open(rec["path"])
            if img.mode != "RGB":
                img = img.convert("RGB")
            ax.imshow(np.asarray(img), aspect="auto",
                      interpolation="lanczos", resample=True)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.tick_params(length=0)
            ax.set_facecolor("none")
            if c["key"] == "orig":
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_linewidth(0.9)
                    sp.set_color("#3A3A3A")
            else:
                ax.set_axis_off()

            xc = col_x[k] + img_w / 2
            t1 = fig.text(fx(xc), fy(top - img_h[s] - CAP_NAME_OFF), c["label"],
                          ha="center", va="top", fontsize=8.0, fontweight="bold",
                          color=C_INK, zorder=6)
            t2 = fig.text(fx(xc), fy(top - img_h[s] - CAP_BPP_OFF),
                          caption_line2(c["key"], rec),
                          ha="center", va="top", fontsize=7.3, color=C_SOFT, zorder=6)
            draw_items.append((s, c["key"], t1, t2))

    # ---- row labels -------------------------------------------------------
    for s in SOURCES:
        cy = row_top[s] - img_h[s] / 2
        fig.text(fx(MARGIN_L + ROWLAB_W * 0.42), fy(cy), s,
                 ha="center", va="center", rotation=90,
                 fontsize=10.0, fontweight="bold", color=C_INK, zorder=6)

    # ---- footer -----------------------------------------------------------
    foot = ("bpp = 8 \u00d7 installed bytes / (768 \u00d7 512); bytes are header-inclusive "
            "container sizes.   A3R4 = current container;  A3R3 = previous container (R015).   "
            "All panels at native 768 \u00d7 512, 300 dpi.")
    fig.text(fx(x0), fy(y_foot), foot, ha="left", va="center",
             fontsize=7.0, color=C_SOFT, zorder=6)

    # ---- QA: text overflow & caption overlap ------------------------------
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    canvas_w = fig.get_size_inches()[0] * fig.dpi
    issues = []
    cap_boxes = {}
    for (s, key, t1, t2) in draw_items:
        for tt in (t1, t2):
            bb = tt.get_window_extent(rend)
            if bb.x0 < 0.5 or bb.x1 > canvas_w - 0.5:
                issues.append(f"text off-canvas: {s}/{key} {tt.get_text()!r}")
            if bb.width > img_w * fig.dpi * 0.98:
                issues.append(f"caption wider than column: {s}/{key} {tt.get_text()!r} "
                              f"{bb.width:.0f}px > {img_w*fig.dpi:.0f}px")
        cap_boxes[(s, key)] = (t1.get_window_extent(rend), t2.get_window_extent(rend))

    for s in SOURCES:
        for a, b in zip(COLUMNS[:-1], COLUMNS[1:]):
            ba, bb_ = cap_boxes[(s, a["key"])], cap_boxes[(s, b["key"])]
            for i in range(2):
                if ba[i].x1 > bb_[i].x0 - 1.0:
                    issues.append(f"caption overlap: {s} {a['key']} vs {b['key']} line{i+1}")

    # the tint blocks must not slice through any caption text
    blk_bot_px = blk_bot * fig.dpi
    for (s, key, t1, t2) in draw_items:
        if cap_boxes[(s, key)][1].y0 < blk_bot_px + 0.5:
            issues.append(f"tint edge cuts caption: {s}/{key}")

    # row-1 captions must not run into the row-2 panels
    if len(SOURCES) > 1:
        r2 = SOURCES[1]
        r2_img_top_px = row_top[r2] * fig.dpi
        for (s, key, t1, t2) in draw_items:
            if s == SOURCES[0] and cap_boxes[(s, key)][1].y0 < r2_img_top_px + 2.0:
                issues.append(f"row-1 caption collides with row 2: {s}/{key}")

    return fig, issues


# --------------------------------------------------------------------------
def main():
    os.makedirs(FIGDIR, exist_ok=True)
    meta = load_metadata()

    fig, issues = build(meta)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight",
                facecolor="white", pad_inches=0.06)
    plt.close(fig)

    # matplotlib always writes an alpha channel; flatten to opaque RGB so the
    # plate drops into LaTeX/Word without a transparency surprise.
    with Image.open(OUT_PNG) as im:
        im.verify()
    with Image.open(OUT_PNG) as im:
        assert im.mode != "RGBA" or im.getchannel("A").getextrema() == (255, 255), \
            "unexpected transparency in the plate"
        im.convert("RGB").save(OUT_PNG, "PNG", dpi=(300, 300), optimize=False)

    with Image.open(OUT_PNG) as im:
        W, H = im.size
        dpi_meta = im.info.get("dpi")
        mode = im.mode

    size_bytes = os.path.getsize(OUT_PNG)
    dpi_x = round(dpi_meta[0]) if dpi_meta else None

    assert W >= 3000, f"plate too narrow: {W}px"
    assert dpi_x == 300, f"unexpected dpi metadata: {dpi_meta}"

    # ---- receipt ----------------------------------------------------------
    panels = []
    for s in SOURCES:
        for k, c in enumerate(COLUMNS, start=1):
            rec = meta[s][c["key"]]
            panels.append(dict(
                column=k,
                source=s,
                method_label=c["label"],
                group=c["group"],
                path=os.path.abspath(rec["path"]),
                sha256=sha256_file(rec["path"]),
                caption_line2=caption_line2(c["key"], rec),
                bpp=rec["bpp"],
                bytes=rec["nbytes"],
                provenance=rec["prov"],
            ))

    receipt = dict(
        generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        output_png=dict(path=OUT_PNG, bytes=size_bytes, width=W, height=H,
                        mode=mode, dpi=300, sha256=sha256_file(OUT_PNG)),
        versions=dict(python=sys.version.split()[0],
                      python_executable=sys.executable,
                      matplotlib=matplotlib.__version__,
                      numpy=np.__version__,
                      pillow=Image.__version__,
                      platform=platform.platform()),
        style_axis=STYLE,
        layout="2 rows (kodim03, kodim23) x 8 columns, 300 dpi",
        groups=dict(original=[1],
                    a3_style_transfer=[2, 3, 4, 5],
                    conventional_reconstruction=[6, 7, 8]),
        subtitle=SUB_TITLE,
        panels=panels,
        substitutions=[],
        qa_issues=issues,
        notes=[
            "Every caption number is read at run time from rows.json / the CSVs / content.bin; none are hard-coded.",
            "R015 belongs to the previous A3R3 container and is not present in rows.json, so its installed size is "
            "content.bin bytes + 11 B header and bpp = 8*installed/(768*512).",
            "bpp is bits per pixel over the 768x512 source raster, i.e. 393216 pixels.",
            "A3 panels perform a target-style transfer (Vector style), not reconstruction; see the figure subtitle.",
            "Column 1 is the untinted reference with a thin border; A3 columns (2-5) and conventional-codec "
            "columns (6-8) carry separate light tints, a group header and a top rule.",
        ],
    )
    with open(OUT_JS, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)

    print(f"WROTE {OUT_PNG}")
    print(f"  {W}x{H} px, {size_bytes} B, dpi={dpi_meta}")
    print(f"WROTE {OUT_JS}")
    print("python", sys.version.split()[0], sys.executable)
    print("matplotlib", matplotlib.__version__, "numpy", np.__version__,
          "pillow", Image.__version__)
    if issues:
        print("QA ISSUES:")
        for i in issues:
            print("  !", i)
    else:
        print("QA: no text overflow, no caption overlap")
    print("\npanels:")
    for p in panels:
        print(f'  c{p["column"]} {p["source"]:8s} {p["method_label"]:20s} '
              f'{"-" if p["bpp"] is None else format(p["bpp"], ".5f")} {p["bytes"]}')


if __name__ == "__main__":
    main()
