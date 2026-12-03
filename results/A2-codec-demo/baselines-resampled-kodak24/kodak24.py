"""Verify Kodak24 packet payloads and publish fixed-source rate-quality frontiers."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
import struct
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageChops

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = HERE.parent / "baselines-resampled"
A3 = ROOT / "results/A3/rd-k32768"
ARCHIVE = ROOT / "deliverables/Kodak24\u539f\u7167\u5168\u91cf\u62a5\u544a"
KODAK = ROOT / "experiments/kodak_style_routes/full24/input/sources"
SOURCES = {f"kodim{i:02}" for i in range(1, 25)}
CODECS = ("vtm_yuv444", "mbt2018", "cheng2020-anchor")
CAP = .24
NR = ("liqe", "qualiclip", "qrealign", "topiq_nr")
WORKERS = ("fr", "ms_ssim", "lpips", "dists", "clip_i", "dinov2", "topiq_fr", *NR)
METRICS = ("psnr_db", "ssim", "ms_ssim", "lpips", "dists", "clip_i", "dinov2", "topiq_fr", *NR)
LOW = {"lpips", "dists"}
HEADER = struct.Struct(">4sBBHHHHHHII")
VTM_SETTINGS = {75: (37, 42, 47), 50: (32, 37, 42, 47), 25: (27, 32, 37, 42)}
CA_SETTINGS = {75: (1, 2), 50: (1, 2, 3), 25: (1, 2)}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def from_json(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def group(rows, *keys):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in keys)].append(row)
    return out


def identity(row):
    return tuple(row[k] for k in ("source", "codec", "setting", "sha256", "reference_sha256", "bitstream_sha256"))


def conventional(path):
    absolute = path.resolve()
    return absolute.relative_to(ROOT).as_posix() if absolute.is_relative_to(ROOT) else absolute.as_posix()


def publish_paths(rows, data):
    asset_root = (HERE / "assets").relative_to(ROOT)
    data = data.resolve()
    for row in rows:
        for field, checksum in (("image", "sha256"), ("stream", "bitstream_sha256"),
                                ("reference", "reference_sha256")):
            path = (ROOT / row[field]).resolve()
            if path.is_relative_to(data):
                asset = path.relative_to(data)
                if asset.parts[0] not in ("vtm", "learned"):
                    raise ValueError(f"Unpublishable {field}: {path}")
                logical = ROOT / asset_root / asset
                if logical.resolve() != path and sha(logical) != row[checksum]:
                    raise ValueError(f"Release asset differs from the measured file: {logical}")
                row[field] = logical.relative_to(ROOT).as_posix()
            else:
                row[field] = path.relative_to(ROOT).as_posix()


def verify_frame(row, packet, dimensions):
    sw, sh = (round(d * row["scale"]) for d in dimensions)
    if sw % 64 or sh % 64:
        raise ValueError(f"Padding would be needed: {row['setting']}")
    codec = row["base_codec"]
    if codec == "vtm_yuv444":
        assert struct.unpack_from("<HH", packet) == dimensions
        assert packet[4:].startswith((b"\x00\x00\x01", b"\x00\x00\x00\x01"))
    else:
        magic, model, quality, ow, oh, w, h, latent_h, latent_w, y_bytes, z_bytes = HEADER.unpack_from(packet)
        assert magic == b"CAS1" and model == CODECS.index(codec)
        assert row["setting"].endswith(f"_q{quality}")
        assert (ow, oh, w, h) == (*dimensions, sw, sh)
        assert min(latent_h, latent_w, y_bytes, z_bytes) > 0
        assert len(packet) == HEADER.size + y_bytes + z_bytes


def checked(row, variant, reused):
    ref, image, stream = (ROOT / row[k] for k in ("reference", "image", "stream"))
    for path, checksum in ((ref, "reference_sha256"), (image, "sha256"), (stream, "bitstream_sha256")):
        assert sha(path) == row[checksum], path
    with Image.open(ref) as original, Image.open(image) as result:
        dimensions = original.size
        assert sorted(dimensions) == [512, 768] and result.size == dimensions
        result.verify()
    count = stream.stat().st_size
    bpp = count * 8 / math.prod(dimensions)
    assert count > 0 and count == int(row["bitstream_bytes"]) and bpp == float(row["bpp"])
    out = dict(row, scale=float(row["scale"]), bpp=bpp, bitstream_bytes=count, variant=variant,
               base_codec=row["codec"].removesuffix("_resampled"), reused=reused,
               source_width=dimensions[0], source_height=dimensions[1], style="")
    if variant == "resampled":
        verify_frame(out, stream.read_bytes(), dimensions)
    return out


def native_rows():
    native = []
    index = {r["original_path"]: ARCHIVE / r["package_path"] for r in read(ARCHIVE / "data/asset-index.csv")}
    originals = set()
    for r in read(ARCHIVE / "report/measurements.csv"):
        if r["track"] != "A" or r["source"] not in SOURCES or r["codec"] not in CODECS or float(r["bpp"]) >= CAP:
            continue
        img, ref, stream = (index[r[name]] for name in ("decoded_path", "source_path", "bitstream_path"))
        source_key = (r["source"], ref)
        if source_key not in originals:
            with Image.open(ref) as archived, Image.open(KODAK / f"{r['source']}.png") as local:
                assert archived.size == local.size
                assert ImageChops.difference(archived.convert("RGB"), local.convert("RGB")).getbbox() is None
            originals.add(source_key)
        if ref not in originals:
            with Image.open(ref) as archive_ref, Image.open(KODAK / f"{r['source']}.png") as current:
                assert archive_ref.size == current.size
                assert ImageChops.difference(archive_ref.convert("RGB"), current.convert("RGB")).getbbox() is None
            originals.add(ref)
        native.append(checked(dict(source=r["source"], codec=r["codec"], setting=r["setting"], scale=1,
                                   image=conventional(img), reference=conventional(ref), stream=conventional(stream),
                                   sha256=r["sha256"], reference_sha256=r["source_sha256"],
                                   bitstream_sha256=r["bitstream_sha256"], bpp=r["bpp"],
                                   bitstream_bytes=r["bitstream_bytes"]), "native", True))
    return native


def grid():
    for codec, choices in ((CODECS[0], VTM_SETTINGS), (CODECS[1], CA_SETTINGS), (CODECS[2], CA_SETTINGS)):
        for source, (scale, qualities) in itertools.product(SOURCES, choices.items()):
            for q in qualities:
                yield source, codec + "_resampled", f"s{scale/100:.2f}_{'qp' if codec == CODECS[0] else 'q'}{q}"


def prepare(data, partial):
    rows = [checked(r, "resampled", True) for manifest in ("vtm.json", "learned.json")
            for r in from_json(OLD / manifest)]
    vtm = data / "vtm-new.json"
    learned = data / "learned-new.json"
    if vtm.exists():
        rows.extend(checked(r, "resampled", False) for r in from_json(vtm))
    elif partial:
        rows.extend(checked(from_json(p), "resampled", False) for p in sorted((data / "vtm").glob("*/*.json")))
    learned_rows = from_json(learned) if learned.exists() else [
        from_json(p) for p in sorted((data / "learned").glob("*/*/*.json"))] if partial else []
    for r in learned_rows:
        installed = data / "learned" / r["codec"] / r["setting"] / r["source"]
        row = dict(r, image=installed.with_suffix(".png").as_posix(),
                   stream=installed.with_suffix(".bin").as_posix(),
                   reference=(KODAK / f"{r['source']}.png").as_posix())
        rows.append(checked(row, "resampled", False))
    keys = {(r["source"], r["codec"], r["setting"]) for r in rows}
    expected = set(grid())
    assert len(keys) == len(rows) and keys <= expected
    if not partial and keys != expected:
        raise ValueError(f"Expected the full 600-point grid, found {len(keys)}.")
    rows.extend(native_rows())
    rows.sort(key=lambda r: (r["variant"], r["codec"], r["source"], r["setting"]))
    data.mkdir(parents=True, exist_ok=True)
    content = (json.dumps(rows, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    snapshot = data / f"inventory-{digest}.json"
    snapshot.write_bytes(content)
    write(HERE / "prepared_inventory.csv", rows)
    print(f"Inventory {snapshot}; counts {dict(Counter(r['variant'] for r in rows))}", flush=True)
    (HERE / "current_inventory.txt").write_text(str(snapshot), encoding="utf-8")
    return snapshot


def frontier(rows, metric):
    sign = -1 if metric in LOW else 1
    xys = [(r["bpp"], r[metric] * sign, r) for r in rows]
    return [r for x, y, r in xys if not any(a <= x and b >= y and (a < x or b > y) for a, b, _ in xys)]


def frontier_tables(rows):
    result = []
    accepted = [r for r in rows if r["bpp"] < CAP]
    same_setting = []
    for (codec, setting), points in group(accepted, "codec", "setting").items():
        if len(points) == len(SOURCES) and {r["source"] for r in points} == SOURCES:
            same_setting.append(dict(codec=codec, setting=setting, base_codec=points[0]["base_codec"],
                                     variant=points[0]["variant"], scale=points[0]["scale"], sources=len(points),
                                     **{k: statistics.mean(r[k] for r in points) for k in ("bpp", *METRICS)}))
    for granularity, data, keys in (("source", accepted, ("source", "base_codec")),
                                    ("kodak24_common_setting", same_setting, ("base_codec",))):
        for key, points in sorted(group(data, *keys).items()):
            codec = key[-1]
            for region in ("native", "resampled", "combined"):
                options = [r for r in points if region == "combined" or r["variant"] == region]
                for metric in METRICS:
                    for r in sorted(frontier(options, metric), key=lambda r: (r["bpp"], r["setting"])):
                        result.append(dict(granularity=granularity, source=key[0] if len(key) == 2 else "",
                                           codec=codec, frontier=region, metric=metric,
                                           objective="min" if metric in LOW else "max", setting=r["setting"],
                                           variant=r["variant"], scale=r["scale"], bpp=r["bpp"], value=r[metric],
                                           n_candidates=len(options), n_sources=r.get("sources", 1)))
    write(HERE / "pareto_comparison_kodak24_under_024.csv", result)
    write(HERE / "common_settings_kodak24_under_024.csv", same_setting)
    return result, same_setting


def finish(snapshot, score, cache):
    prepared = from_json(snapshot)
    scored = {identity(r): r for r in read(score)}
    if len(scored) != len(prepared) or {identity(r) for r in prepared} != set(scored):
        raise ValueError("Score rows do not match the frozen inventory.")
    for row in prepared:
        official = scored[identity(row)]
        for metric in METRICS:
            row[metric] = float(official[metric])
            assert math.isfinite(row[metric]), (metric, row["image"])
    spatial = [r for r in prepared if r["variant"] == "resampled"]
    native = [r for r in prepared if r["variant"] == "native"]
    assert len(spatial) == 600 and {r["source"] for r in spatial} == SOURCES
    assert sum(r["reused"] for r in spatial) == 75
    assert {r["source"] for r in native} == SOURCES
    lines = [f"resampled_rows={len(spatial)}/600; reused=75; newly encoded=525",
             f"native_under_024={len(native)}; all Kodak sources={len(SOURCES)}",
             "PNG shape, image/source/stream SHA-256, packet framing, and bpp replay verified.",
             "max_abs_bpp_error=0",
             f"frozen_scoring_inventory_sha256={sha(snapshot)}"]
    cloud = from_json(HERE / "learned-cloud-install.json")
    assert cloud["cloud_measurements"] == 294 and cloud["verified_point_files"] == 882
    lines.append(f"compressai_cloud_archive_sha256={cloud['archive_sha256']}; "
                 f"verified_point_files=882; archived_windows_probe={len(cloud['windows_probe_binaries_saved'])}")
    nr_pids = set()
    receipts = {}
    for metric in WORKERS:
        path = cache / "scores" / f"{metric}.receipt.json"
        r = from_json(path)
        receipts[path.name] = path.read_bytes()
        pinned = from_json(A3 / "scores" / f"{metric}.receipt.json")
        assert r["inventory_sha256"] == sha(snapshot)
        assert r["protocol"] == pinned["protocol"]
        assert sorted(r["weights_sha256"].values()) == sorted(pinned["weights_sha256"].values())
        assert r["scored"] == r["applicable"] == len(prepared) and r["missing"] == 0
        if metric in NR:
            nr_pids.add(r["pid"])
        lines.append(f"{metric}: PID={r['pid']} frozen=true n={r['scored']} missing=0 "
                     f"new={r['inferences']} cache={r['cache_hits']}")
    assert len(nr_pids) == len(NR)
    lines.append("official_nr_distinct_pids=true")
    receipt_dir = HERE / "score-receipts"
    receipt_dir.mkdir(exist_ok=True)
    for name, raw in receipts.items():
        (receipt_dir / name).write_bytes(raw)
    publish_paths(prepared, cache)
    write(HERE / "measurements_resampled_kodak24.csv", spatial)
    write(HERE / "measurements_native_kodak24_under_024.csv", native)
    fronts, means = frontier_tables(prepared)
    (HERE / "verification.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = ["# Kodak24 空间重采样基线", "",
              f"全量 24 张原照共 600 个重采样点，核验复用 75 个，另实编实解 525 个。"
              f"另关联 Track A 原生码流 {len(native)} 个严格低于 0.24 bpp 的实测点。", "",
              "所有码率按原始 393,216 像素和完整码包字节数计算。降采样和升采样均用 Pillow 双三次插值。"
              "原照重建使用官方冻结指标，四个无参考模型分进程评分。", "",
              "Windows CPU 的 MS-SSIM 曾在 oneDNN 卷积出现原生异常，关闭该 CPU 后端后通过了单图诊断。"
              "正式结果沿用同一冻结评分脚本、参考图、参数和公式，在 GPU 上补齐剩余 121 张。"
              "此前已成功的缓存按图像及参考图的 SHA-256 匹配。", "",
              "新增 PNG 与码流的仓库相对路径位于本目录 assets/vtm 和 assets/learned 下。"
              "复用的重采样资产仍位于三源基线目录。原生 Track A 图像与码流来自 Kodak24 原照全量报告的 media 目录，"
              "旧工作路径与归档路径的对应关系见该报告的 data/asset-index.csv。", "",
              "| 编码器 | 缩放测点 | 缩放 <0.24 | 缩放 ≤0.02 | ≤0.02 有缩放点的源 | 原生 <0.24 |",
              "|---|---:|---:|---:|---:|---:|"]
    for codec in CODECS:
        data = [r for r in spatial if r["base_codec"] == codec]
        at_budget = [r for r in data if r["bpp"] <= .02]
        report.append(f"| {codec} | {len(data)} | {sum(r['bpp'] < CAP for r in data)} | {len(at_budget)} | "
                      f"{len({r['source'] for r in at_budget})}/24 | {sum(r['base_codec']==codec for r in native)} |")
    report.extend(["", f"逐源前沿覆盖实际 bpp 严格低于 0.24 的候选点。24 源共同设定前沿先保留每源均达标的相同设定，"
                       f"再对固定 24 源取等权均值。共有 {len(means)} 个满足这一条件的设定，前沿表总计 {len(fronts)} 行。"
                       "LPIPS 和 DISTS 取低值，其余指标取高值。"
                       "Cheng2020 Anchor 与 MBT2018 原生工作点覆盖不足 24 源，其合格点保留在逐源前沿。", "",
                   "- [重采样逐点表](measurements_resampled_kodak24.csv)",
                   "- [原生逐点表](measurements_native_kodak24_under_024.csv)",
                   "- [逐源与 24 源帕累托前沿](pareto_comparison_kodak24_under_024.csv)",
                   "- [码流、指标与进程验收](verification.log)"])
    (HERE / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "finish"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--scored", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.data, args.partial)
    else:
        finish(args.snapshot, args.scored, args.data)
