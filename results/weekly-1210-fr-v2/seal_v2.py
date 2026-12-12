"""Verify and seal the V2 development panel and, when supplied, all holdout evidence."""
import argparse
import json
from itertools import product
from pathlib import Path
import shutil
import subprocess
import sys

from fig_fr_v2 import BASES, E_ARMS, H_ARMS, STYLES, WIRE_RATES, choose, load_panel
from review_v2 import key, load, sha, write
from route_a_render import DEV_RATES, DEV_SOURCES, SCHEDULES


def read_json(path):
    return json.loads(path.read_bytes())


def copy(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file() or sha(source) != sha(dest):
        shutil.copyfile(source, dest)


def score_pair(root):
    path = root / "scores.csv"
    receipt_path = root / "scores.receipt.json"
    receipt = read_json(receipt_path)
    if receipt["scores_sha256"] != sha(path) or len({x["pid"] for x in receipt["backends"]}) != 3:
        raise ValueError(f"Frozen score SHA-256 or independent worker receipt mismatch: {path}")
    return path, receipt_path


def verify_development(cloud, output, repo, streams):
    work = repo / "work/weekly-1210-fr"
    paths = {BASES[0]: work / "upstream/stage1_pilot/S0_baseline/scores.csv",
             BASES[1]: work / "scores/Early_content_only/scores.csv"}
    tables = {n: load_panel(p, DEV_RATES) for n, p in paths.items()}
    expected = {key(r): r for r in read_json(output / "a3r5-wire-audit.json")}
    if expected.keys() != set(product(DEV_SOURCES, WIRE_RATES, STYLES)):
        raise ValueError("Independent A3R5 wire audit lacks the complete dev panel")
    for row in expected.values():
        packet = streams / row["stream"]
        if packet.stat().st_size != row["installed_bytes"] or sha(packet) != row["stream_sha256"]:
            raise ValueError(f"Physical A3R5 packet differs: {packet}")
    caps = dict(R015=737, R055=2703, R120=5898, R220=10813)
    messages, sizes = [], []
    for arm in (*SCHEDULES, *H_ARMS):
        path, receipt_path = score_pair(cloud / "scores" / arm)
        paths[arm] = path
        hybrid = arm in H_ARMS
        rates = WIRE_RATES if hybrid else DEV_RATES
        table = tables[arm] = load_panel(path, rates)
        origin = cloud / ("hybrid" if hybrid else "dev") / arm
        for (s,t,style), row in table.items():
            image = origin / f"{s}-{t}" / f"{style}.png"
            rendered = read_json(image.with_suffix(".json"))
            ref = tables[BASES[0]][s,t,style]
            if (row["scheme"] != arm or row["reference_sha256"] != ref["reference_sha256"]
                    or row["image_sha256"] != rendered["output_sha256"] or row["image_sha256"] != sha(image)):
                raise ValueError(f"Image, rendering receipt, or reference SHA-256 differs: {image}")
            installed = int(row["installed_bytes"])
            if (installed != rendered["installed_bytes"] or float(row["installed_bpp"]) != installed*8/393216
                    or (t in caps and installed > caps[t])):
                raise ValueError(f"Physical rate mismatch: {arm}/{s}/{t}/{style}")
            if hybrid:
                pins = expected[s,t,style]
                if any(str(row[k]) != str(pins[k]) for k in ("installed_bytes", "stream_sha256", "theta_sha256", "webp_sha256")):
                    raise ValueError(f"Hybrid score does not bind verified physical stream: {image}")
            else:
                for field in ("input_sha256", "first_use_sha256", "theta_sha256", "content_frame_sha256",
                              "style_sha256", "first_use_bytes", "max_abs_error"):
                    if str(row[field]) != str(rendered[field]):
                        raise ValueError(f"Route A physical wire receipt differs: {image}/{field}")
                if (int(row["max_abs_error"]) or float(row["first_use_bpp"]) != int(row["first_use_bytes"])*8/393216):
                    raise ValueError(f"Invalid Route A wire evidence: {image}")
        archive = output / "frozen-scores" / "development" / arm
        copy(path, archive / path.name)
        copy(receipt_path, archive / receipt_path.name)
        messages.append(f"PASS {arm} frozen scores, {len(table)} PNG hashes, RGB source pins and physical-rate receipts.")
        for rate in rates:
            group = [int(row["installed_bytes"]) for row in table.values() if row["tag"] == rate]
            sizes.append(dict(scheme=arm, tag=rate, rows=len(group), byte_cap=caps.get(rate, ""),
                              installed_bytes_min=min(group), installed_bytes_max=max(group),
                              installed_bpp_min=min(group)*8/393216, installed_bpp_max=max(group)*8/393216))
    for arm in BASES:
        copy(paths[arm], output / "frozen-scores/development" / arm / "scores.csv")
    write(output / "physical-rate-audit.csv", sizes)
    gate_path = output / "route-a-gate.json"
    gate = read_json(gate_path)
    _, winner, _ = choose(tables, gate_path)
    if (not set((*BASES, *E_ARMS)) <= gate["score_sha256"].keys() or
            any(sha(paths[n]) != h for n,h in gate["score_sha256"].items())):
        raise ValueError("Official gate input SHA-256 differs")
    figure = read_json(output / "fig_fr_v2_receipt.json")
    if (figure["winner"] != winner or figure["score_sha256"] != {n:sha(p) for n,p in paths.items()}
            or len(figure["figures_sha256"]) != 3 or
            any(sha(output / n) != h for n,h in figure["figures_sha256"].items())):
        raise ValueError("Figure files or nine-arm score bindings differ from receipt")
    visual = load(output / "fig_fr_v2_visual_verification.csv")
    roster = set(product(("kodim03", "kodim23"), ("R015", "R220"), STYLES, (*BASES, figure["visual_e"], *H_ARMS)))
    if len(visual) != 80 or {(*key(r),r["scheme"]) for r in visual} != roster or any(
        r[k] != tables[r["scheme"]][key(r)][k] for r in visual for k in ("image_sha256", "reference_sha256")
    ):
        raise ValueError("Figure photo inventory did not match the five scored columns")
    messages.extend(("PASS 48 unique physical A3R5 streams verified byte-for-byte on disk.",
                     f"PASS official development gate and nine-arm figure receipts. Winner: {winner}.",
                     "PASS visual roster: 16 rows, 6 columns, 80 score-bound PNGs plus 16 source positions."))
    return winner, messages


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cloud", type=Path)
    p.add_argument("streams", type=Path)
    p.add_argument("--holdout", type=Path)
    a = p.parse_args()
    out = Path(__file__).resolve().parent
    winner, messages = verify_development(a.cloud, out, out.parents[1], a.streams)
    if a.holdout is None:
        messages.append("PENDING holdout gate, frozen 144-row panel and 144 RGB PSNR replays.")
    else:
        official_gate = read_json(out / "route-a-gate.json")
        launch_path = a.holdout / "route-a-gate.json"
        launch_gate = read_json(launch_path)
        pinned_arms = (*BASES, *E_ARMS)
        if (launch_gate["winner"] != winner or official_gate["qualified"] != launch_gate["qualified"]
                or any(launch_gate["score_sha256"][n] != official_gate["score_sha256"][n] for n in pinned_arms)):
            raise ValueError("Holdout launch gate disagrees with official E-arm development evidence")
        subprocess.run([sys.executable, "-B", str(out / "route-a-holdout-review.py"), str(a.holdout),
                        str(out / "route-a-holdout-gate.json"), "--require-png", "--require-frozen-workers"], check=True)
        path, receipt_path = score_pair(a.holdout / "scores" / winner)
        if len(load(path)) != 144 or len(load(out / "route-a-holdout-psnr-replay.csv")) != 144:
            raise ValueError("Incomplete holdout scores or PSNR replay")
        archive = out / "frozen-scores/holdout" / winner
        copy(path, archive / path.name)
        copy(receipt_path, archive / receipt_path.name)
        worker = read_json(out / "route-a-holdout-worker-verification.json")
        if worker["records"] != 144 or worker["scores_sha256"] != sha(path) or len(worker["verified_files_sha256"]) != 7:
            raise ValueError("Strict holdout worker verification is incomplete")
        for name, digest in worker["verified_files_sha256"].items():
            artifact = path.parent / "scores_frozen" / name
            if sha(artifact) != digest:
                raise ValueError(f"Frozen holdout evidence differs: {artifact}")
            copy(artifact, archive / "scores_frozen" / name)
        copy(launch_path, out / "frozen-scores/holdout/development-gate-at-launch.json")
        holdout_gate = read_json(out / "route-a-holdout-gate.json")
        if not holdout_gate["panels"][winner]["minimum_gate_pass"]:
            raise ValueError("Holdout gate did not qualify the development winner")
        messages.append("PASS holdout gate, 144 frozen scores, 144 RGB PSNR replays and seven frozen worker files.")
    (out / "verification.log").write_text("\n".join(messages) + "\n", encoding="utf-8")
    files = [f for f in out.rglob("*") if f.is_file() and "__pycache__" not in f.parts
             and f.name != "SHA256SUMS" and f.suffix not in {".pyc", ".bin"}
             and (f.suffix.lower() not in {".png", ".jpg", ".jpeg"} or f.name.startswith("fig_"))]
    (out / "SHA256SUMS").write_text("".join(f"{sha(f)}  {f.relative_to(out).as_posix()}\n" for f in sorted(files)),
                                  encoding="utf-8")
    print("\n".join(messages))


if __name__ == "__main__":
    main()


