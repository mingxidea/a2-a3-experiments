"""Expand the verified VTM encoding/receive pipeline across the remaining Kodak sources."""
import argparse
import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "baselines-resampled"
REUSE = {"kodim03", "kodim13", "kodim23"}
SOURCES = [f"kodim{i:02}" for i in range(1, 25)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    out = args.data.resolve()
    out.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("frozen_vtm", OLD / "vtm_resampled.py")
    codec = importlib.util.module_from_spec(spec)
    text = (OLD / "vtm_resampled.py").read_text("utf-8-sig")
    text = text.replace("image.relative_to(ROOT).as_posix()", "image.as_posix()")
    text = text.replace("reference.relative_to(ROOT).as_posix()", "reference.as_posix()")
    text = text.replace("stream.relative_to(ROOT).as_posix()", "stream.as_posix()")
    codec.__file__ = str(OLD / "vtm_resampled.py")
    exec(compile(text, codec.__file__, "exec"), codec.__dict__)
    codec.HERE = out
    protocol = json.loads(codec.TRACK_A.read_bytes())
    protocol["receipt_name"] = codec.TRACK_A.name
    for key in ("encoder", "decoder", "config", "ffmpeg"):
        assert codec.sha(Path(protocol[key]).read_bytes()) == protocol[f"{key}_sha256"]
    jobs = [(s, scale, qp) for s in SOURCES if s not in REUSE
            for scale, qps in codec.MATRIX.items() for qp in qps]
    rows = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(encode, codec, out, proto=protocol, source=src, scale=scale, qp=qp)
                   for src, scale, qp in jobs]
        for future in as_completed(futures):
            rows.append(future.result())
            if len(rows) % 12 == 0 or len(rows) == len(jobs):
                print(f"VTM received {len(rows)}/{len(jobs)} new points", flush=True)
    (out / "vtm-new.json").write_text(json.dumps(sorted(rows, key=lambda r: (r["source"], r["setting"])), indent=2),
                                     encoding="utf-8")


def encode(codec, out, proto, source, scale, qp):
    setting = f"s{scale/100:.2f}_qp{qp}"
    receipt = out / "vtm" / setting / f"{source}.json"
    if receipt.is_file():
        row = json.loads(receipt.read_bytes())
        if all(Path(row[k]).is_file() and codec.sha(Path(row[k]).read_bytes()) == row[h]
               for k, h in (("image", "sha256"), ("stream", "bitstream_sha256"),
                            ("reference", "reference_sha256"))):
            return row
    row = codec.encode(source, scale, qp, proto)
    tmp = receipt.with_suffix(".tmp")
    tmp.write_text(json.dumps(row), encoding="utf-8")
    tmp.replace(receipt)
    return row


if __name__ == "__main__":
    main()
