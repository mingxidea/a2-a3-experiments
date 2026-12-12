"""Restore hash-pinned A7 streams from saved fit frames and run the E1 wire audit."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

from route_a_render import DEV_RATES, DEV_SOURCES


def atomic(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(blob)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a7", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--a2", type=Path, default=Path("/root/cloud-storage/A2-kodak24"))
    p.add_argument("--t2", type=Path, help="Optional archived beta25 directory containing fit and prepared.json")
    args, more = p.parse_known_args()
    inputs = args.inputs or args.a7 / "inputs"
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(args.a7 / "receiver"), str(args.a2), str(inputs)]
    import pilot
    import wire

    assets = args.a2 / "received"
    registry = {r["id"]: r for r in json.loads((assets / "manifest.json").read_bytes())["styles"]}

    def recover(row, content, root, installed_path, first_use_path):
        style = row["style"]
        bank_row = registry[style]
        bank = (assets / bank_row["bank"]).read_bytes()
        request = wire.frame(3, bytes([wire.STYLES.index(style)]))
        pilot.require(len(request) == 6, "Expected the frozen six-byte style request")
        entry = wire.frame(1, content)
        warm = entry + request
        cold = entry + wire.frame(2, bank) + request
        pilot.require(pilot.sha(bank) == row["style_bank_sha256"] == bank_row["bank_sha256"],
                      f"Style bank hash changed: {style}")
        pilot.require(pilot.sha(content) == row["content_frame_sha256"], "Content frame hash changed")
        for mode, path, blob in (("installed", installed_path, warm), ("first_use", first_use_path, cold)):
            pilot.require(pilot.sha(blob) == row[f"{mode}_sha256"]
                          and len(blob) == int(row[f"{mode}_bytes"]), f"Archive hash or length mismatch: {path}")
            dest = (root / path).resolve()
            dest.relative_to(root.resolve())
            if dest.exists():
                pilot.require(dest.read_bytes() == blob, f"Conflicting physical stream: {dest}")
            else:
                atomic(dest, blob)

    overlay = args.out / "verified-inputs"
    audit = inputs / "audit/packets/wire_stream_pairs_960.csv"
    restored = set()
    for r in pilot.readcsv(audit):
        source, tag, style = (r[k] for k in ("source", "tag", "style"))
        if tag != "R_text" or source not in DEV_SOURCES or style not in pilot.STYLES:
            continue
        key = f"{source}-{tag}"
        fit = inputs / "assets/fit" / key
        recover(r, (fit / "content.bin").read_bytes(), overlay,
                f"wire/{key}/{style}.installed.bin", f"wire/{key}/{style}.first-use.bin")
        ref = fit / "reference.npy"
        if ref.exists():
            atomic(overlay / f"assets/fit/{key}/reference.npy", ref.read_bytes())
        restored.add((source, style))
    pilot.require(len(restored) == 12, f"Expected twelve R_text pairs, found {len(restored)}")
    print("Verified twelve R_text stream pairs against both archived digests.", flush=True)
    render = [sys.executable, str(Path(__file__).with_name("route_a_render.py")), str(args.a7), str(args.out)]
    shared = ["--verify-only", "--wire-overlay", str(overlay), "--inputs", str(inputs), "--a2", str(args.a2), *more]
    subprocess.run([*render, "E1_mild_comp", *shared], check=True)

    if args.t2:
        arm = args.t2
        rows = json.loads((arm / "prepared.json").read_bytes())
        expected = {(s, t, k) for s in DEV_SOURCES for t in DEV_RATES[1:] for k in pilot.STYLES}
        pilot.require(len(rows) == 48 and {(r["source"], r["tag"], r["style"]) for r in rows} == expected,
                      "Unexpected T2 prepared panel")
        rebuilt = overlay / "T2_beta25_relaxed"
        for row in rows:
            fit = arm / "fit" / row["key"]
            content = (fit / "content.bin").read_bytes()
            evidence = dict(row, installed_sha256=row["stream_sha256"],
                            first_use_sha256=row["first_use_stream_sha256"],
                            style_bank_sha256=row["style_sha256"])
            recover(evidence, content, rebuilt, row["stream"], row["first_use_stream"])
            reference = fit / "reference.npy"
            if reference.exists():
                atomic(rebuilt / "fit" / row["key"] / "reference.npy", reference.read_bytes())
        atomic(rebuilt / "prepared.json", (arm / "prepared.json").read_bytes())
        subprocess.run([*render, "T2__Early_content_only", "--t2", str(rebuilt), *shared], check=True)


if __name__ == "__main__":
    main()

