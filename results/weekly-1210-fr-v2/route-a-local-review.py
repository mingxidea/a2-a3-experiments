"""Independently verify and compare received Route A development renders."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import fmean
import subprocess
import sys
import tarfile

import review_v2 as review
from route_a_gate import FLOORS, FR, SELECT, STYLES, load, summarize, verify_pair
from route_a_render import DEV_RATES, DEV_SOURCES, SCHEDULES


def verify_t2_archive(path, frozen, roster):
    def checked(read):
        if sha256(read("prepared.json")).hexdigest() != review.sha(frozen):
            raise ValueError("Recovered T2 prepared.json differs from frozen archive")
        for row in roster.values():
            for filename, digest, size in (
                ("stream", "input_sha256", "installed_bytes"),
                ("first_use_stream", "first_use_sha256", "first_use_bytes"),
            ):
                packet = read(row[filename])
                if len(packet) != row[size] or sha256(packet).hexdigest() != row[digest]:
                    raise ValueError(f"Recovered T2 bytes differ: {row[filename]}")

    if path.is_dir():
        checked(lambda name: (path / name).read_bytes())
    else:
        with tarfile.open(path, "r:*") as archive:
            root = "stage2/T2_beta25_relaxed/"

            def read(name):
                member = archive.getmember(root + name)
                if not member.isreg():
                    raise ValueError(f"Expected regular archive member: {member.name}")
                with archive.extractfile(member) as stream:
                    return stream.read()

            checked(read)
    return dict(packet_pairs=len(roster), physical_files=2 * len(roster),
                prepared_sha256=review.sha(frozen), archive_sha256=None if path.is_dir() else review.sha(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cloud", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--t2-recovery", type=Path, default=Path(__file__).with_name("T2_beta25_relaxed-recovery.tar.gz"),
                        help="Recovery archive or extracted T2_beta25_relaxed directory")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    work = repo / "work/weekly-1210-fr"
    stage = work / "upstream/stage1_pilot"
    ref = repo / "experiments/kodak_style_routes/full24/input/sources"
    expected = set(product(DEV_SOURCES, DEV_RATES, STYLES))
    paths = {"S0_baseline": stage / "S0_baseline/scores.csv",
             "Early_content_only": work / "scores/Early_content_only/scores.csv"}
    baselines = {name: load(path, expected) for name, path in paths.items()}
    base, early = baselines.values()
    verify_pair(early, base, True)
    evidence = json.loads((stage / "s0_equivalence.json").read_bytes())
    if (evidence["input_sha256"] != review.sha(paths["S0_baseline"])
            or evidence["manifest_sha256"] != review.sha(stage / "S0_baseline/manifest.csv")
            or evidence["rows"] != len(expected) or not evidence["passed"]):
        raise ValueError("S0 archive differs from the frozen equivalence receipt")
    extension = review.sha(Path(__file__).with_name("route_a_render.py"))
    pins = {source: review.sha(ref / f"{source}.png") for source in DEV_SOURCES}
    rows = []
    status = {}
    frozen_panels = dict(baselines)
    endpoint = []
    early_stats = summarize(early, DEV_SOURCES, DEV_RATES)["favorable_endpoint_gain"]
    wire = ("input_sha256", "first_use_sha256", "content_frame_sha256", "theta_sha256",
            "style_sha256", "installed_bytes", "first_use_bytes")
    archived_streams = work / "download/native-control/render/streams"
    t2_root = work / "beta/stage2/T2_beta25_relaxed"
    t2_manifest = t2_root / "prepared.json"
    t2_rows = json.loads(t2_manifest.read_bytes())
    t2 = {review.key(row): row for row in t2_rows}
    if len(t2_rows) != 48 or t2.keys() != {k for k in expected if k[1] != "R_text"}:
        raise ValueError("Frozen T2 roster differs")
    recovery = verify_t2_archive(args.t2_recovery, t2_manifest, t2) if args.t2_recovery.exists() else None
    for scheme, schedule in SCHEDULES.items():
        folder = args.cloud / "dev" / scheme
        panel = {}
        frozen = {}
        for receipt in sorted(folder.glob("*/*.json")):
            image = receipt.with_suffix(".png")
            if not image.is_file():
                continue
            row = json.loads(receipt.read_bytes())
            key = review.key(row)
            source, tag, style = key
            if (key not in expected or key in panel or row["scheme"] != scheme
                    or receipt.parent.name != f"{source}-{tag}" or receipt.stem != style
                    or row["output_sha256"] != review.sha(image)
                    or pins[source] != base[key]["reference_sha256"]):
                raise ValueError(f"Receipt identity, reference or image mismatch: {receipt}")
            old = json.loads((work / "download/Early_content_only" / receipt.relative_to(folder)).read_bytes())
            packet = t2[key] if scheme.startswith("T2__") and tag != "R_text" else old
            if (old["output_sha256"] != early[key]["image_sha256"]
                    or any(row[k] != packet[k] for k in wire)
                    or row["max_abs_error"] != 0
                    or any(float(row[k + "_bpp"]) != row[k + "_bytes"] * 8 / 393216
                           for k in ("installed", "first_use"))):
                raise ValueError(f"Packet differs from frozen Early cell: {receipt}")
            fields = row["schedule"]
            actual = tuple(tuple(fields[k]) for k in ("content", "style", "alpha", "transition"))
            if (actual != schedule[:4] or fields["neutral_steps"] != schedule[4] or fields["gamma"] != 1
                    or row["extension_sha256"] != extension or row["seed"] != 42 or row["cfg"] != 4
                    or not row["native_cfg"] or row["denoise_steps"] != 30
                    or row["native_sigmas"] != row["used_sigmas"] or row["used_sigmas"] != old["used_sigmas"]):
                raise ValueError(f"Schedule differs from frozen specification: {receipt}")
            reference = ref / f"{source}.png"
            panel[key] = {k: row[k] for k in ("source", "tag", "style", "scheme", *wire, "installed_bpp",
                                              "first_use_bpp")}
            for suffix, mode, hash_field in (("installed", "installed", "input_sha256"),
                                             ("first-use", "first_use", "first_use_sha256")):
                packet_path = archived_streams / receipt.parent.name / f"{style}.{suffix}.bin"
                archived_bin = packet is old and packet_path.is_file()
                if archived_bin and (review.sha(packet_path) != row[hash_field]
                                or packet_path.stat().st_size != row[mode + "_bytes"]):
                    raise ValueError(f"Physical archive bytes differ: {packet_path}")
                panel[key][mode + "_bin_checked"] = archived_bin or (packet is not old and recovery is not None)
            panel[key].update(reference_sha256=pins[source], image_sha256=row["output_sha256"],
                              **review.pixels(reference, image))
        manifest = folder / "manifest.csv"
        if manifest.is_file():
            manifest_panel = load(manifest, expected)
            for key, row in panel.items():
                for name in ("installed_bpp", "first_use_bpp"):
                    if float(manifest_panel[key][name]) != float(row[name]):
                        raise ValueError(f"Manifest differs from verified receipt: {scheme}/{key}")
        scores = args.cloud / "scores" / scheme / "scores.csv"
        score_receipt = scores.with_suffix(".receipt.json")
        if panel.keys() == expected and scores.exists() and score_receipt.exists():
            if json.loads(score_receipt.read_bytes())["scores_sha256"] != review.sha(scores):
                raise ValueError(f"Score checksum mismatch: {scores}")
            frozen = load(scores, expected)
            verify_pair(frozen, base, not scheme.startswith("T2__"))
            for key, row in panel.items():
                score = frozen[key]
                if any(row[k] != score[k] for k in ("image_sha256", "reference_sha256", "input_sha256")):
                    raise ValueError(f"Frozen scores differ from verified image: {key}")
                row.update({m: score[m] for m in review.METRICS})
        rows.extend(panel.values())
        item = status[scheme] = dict(verified_pngs=len(panel), scored_cells=len(frozen),
                                     manifest_complete=manifest.is_file(), gate_pass=None,
                                     local_physical_pairs=sum(r["installed_bin_checked"] and r["first_use_bin_checked"]
                                                              for r in panel.values()))
        endpoints = [(source, style) for source, rate, style in expected if rate == "R015"]
        if all((source, rate, style) in panel
               for (source, style), rate in product(endpoints, ("R015", "R220"))):
            gain = fmean(float(panel[source, "R220", style]["psnr_db"])
                         - float(panel[source, "R015", style]["psnr_db"]) for source, style in endpoints)
            item["local_psnr_gain"] = gain
            item["local_psnr_gain_delta_vs_early"] = gain - early_stats["psnr_db"]
        if frozen:
            frozen_panels[scheme] = frozen
            stats = summarize(frozen, DEV_SOURCES, DEV_RATES)
            item.update(stats)
            item["guard_delta_vs_s0"] = {m: fmean(float(frozen[k][m]) - float(base[k][m]) for k in expected)
                                           for m in FLOORS}
            item["gain_delta_vs_early"] = {m: stats["favorable_endpoint_gain"][m] - early_stats[m] for m in SELECT}
            if scheme.startswith("E"):
                item["gate_pass"] = (all(item["guard_delta_vs_s0"][m] >= floor for m, floor in FLOORS.items())
                                     and all(delta > 0 for delta in item["gain_delta_vs_early"].values()))
    if all(status[name]["scored_cells"] == len(expected) for name in SCHEDULES if name.startswith("E")):
        args.out.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-B", str(Path(__file__).with_name("route_a_gate.py")),
                   str(paths["S0_baseline"]), str(paths["Early_content_only"]),
                   str(args.out / "route-a-gate.json")]
        for scheme, item in status.items():
            if scheme.startswith("E") and item["scored_cells"] == len(expected):
                command.extend(["--candidate", scheme, str(args.cloud / "scores" / scheme / "scores.csv")])
        subprocess.run(command, check=True)
    for scheme, panel in (*baselines.items(), *((name, {review.key(r): r for r in rows if r["scheme"] == name})
                                                for name in SCHEDULES)):
        for source in DEV_SOURCES:
            for metric, direction in FR.items():
                pairs = [(panel.get((source, "R015", style), {}), panel.get((source, "R220", style), {}))
                         for style in STYLES]
                values = [(float(lo[metric]), float(hi[metric])) for lo, hi in pairs if metric in lo and metric in hi]
                if values:
                    endpoint.append(dict(scheme=scheme, source=source, metric=metric, styles=len(values),
                                         r015=fmean(lo for lo, _ in values), r220=fmean(hi for _, hi in values),
                                         favorable_gain=fmean(direction * (hi - lo) for lo, hi in values)))
    args.out.mkdir(parents=True, exist_ok=True)
    if recovery:
        (args.out / "route-a-t2-recovery-verification.json").write_text(
            json.dumps(recovery, indent=2) + "\n", encoding="utf-8")
    comparison = []
    text_cells = []
    matched = {
        "T2__Early_content_only": "Early_content_only",
        "T2__E3_style_preserving": "E3_style_preserving_boost",
    }
    for scheme, control in matched.items():
        if scheme not in frozen_panels or control not in frozen_panels:
            continue
        candidate, old = frozen_panels[scheme], frozen_panels[control]
        for key in sorted(expected):
            if key[1] != "R_text":
                continue
            left, right = candidate[key], old[key]
            if any(float(left[field]) != float(right[field]) for field in ("installed_bpp", "first_use_bpp")):
                raise ValueError(f"R_text payload accounting changed: {scheme}/{key}")
            if right.get("input_sha256") and left["input_sha256"] != right["input_sha256"]:
                raise ValueError(f"R_text input payload changed: {scheme}/{key}")
            text_cells.append(dict(scheme=scheme, control=control, source=key[0], tag=key[1], style=key[2],
                                   candidate_png_sha256=left["image_sha256"], control_png_sha256=right["image_sha256"],
                                   same_png=left["image_sha256"] == right["image_sha256"],
                                   **{f"delta_{m}": float(left[m]) - float(right[m]) for m in review.METRICS}))
        for scope, cells in (
            ("R_text", [key for key in sorted(expected) if key[1] == "R_text"]),
            ("content", [key for key in sorted(expected) if key[1] != "R_text"]),
            *((rate, [key for key in sorted(expected) if key[1] == rate]) for rate in DEV_RATES[1:]),
        ):
            for metric in ("installed_bpp", "first_use_bpp", *review.METRICS):
                deltas = [float(candidate[key][metric]) - float(old[key][metric]) for key in cells]
                comparison.append(dict(scheme=scheme, same_schedule_control=control, scope=scope, metric=metric,
                                       cells=len(cells), matched_image_bytes=sum(
                                           candidate[key]["image_sha256"] == old[key]["image_sha256"] for key in cells),
                                       mean_paired_delta=fmean(deltas), minimum=min(deltas), maximum=max(deltas),
                                       max_absolute=max(map(abs, deltas)),
                                       favorable_mean_paired_delta=fmean(deltas) * FR[metric] if metric in FR else ""))
    review.write(args.out / "route-a-t2-text-controls.csv", text_cells)
    review.write(args.out / "route-a-t2-matched-schedules.csv", comparison)
    review.write(args.out / "route-a-verified-images.csv", rows)
    review.write(args.out / "route-a-paired-images.csv", review.paired_rows(rows, baselines))
    review.write(args.out / "route-a-source-endpoints.csv", endpoint)
    review.write(args.out / "route-a-rate-changes.csv", review.rate_changes(rows, baselines))
    (args.out / "route-a-status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print({name: (state["verified_pngs"], state["scored_cells"], state["gate_pass"])
           for name, state in status.items()})


if __name__ == "__main__":
    main()
