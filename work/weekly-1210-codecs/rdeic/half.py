"""RDEIC 0.1-step2 at half spatial resolution with a delivered original-size header."""
import argparse
import csv
import json
import os
from pathlib import Path
import struct
import tempfile
import time

import codec
import decode_cuda

RESULTS = codec.RESULTS / "half"
HEADER = struct.Struct(">4sBHH")
MAGIC = b"RDH1"
PROFILE = 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("encode", "decode"))
    parser.add_argument("--source", choices=tuple(f"kodim{i:02}" for i in range(1, 25)))
    parser.add_argument("--threads", default=6, type=int)
    args = parser.parse_args()
    torch = codec.init_dependencies(args.threads)
    from PIL import Image
    import numpy as np
    from utils.utils import read_body
    if args.mode == "encode":
        model, receipt = codec.load_model(torch, "cpu")
    else:
        model, receipt = decode_cuda.offload_load(torch, "cuda")
    receipt["wrapper_sha256"] = codec.sha(Path(__file__))
    receipt["base_wrapper_sha256"] = codec.sha(Path(codec.__file__))
    receipt["header_bytes"] = HEADER.size
    receipt["pillow"] = Image.__version__
    receipt["resize_filter"] = "Pillow BICUBIC"
    directory = RESULTS / "smoke" if args.source else RESULTS
    (directory/"streams").mkdir(parents=True, exist_ok=True)
    (directory/"images").mkdir(exist_ok=True)
    sources = [args.source] if args.source else [f"kodim{i:02}" for i in range(1,25)]
    rows = []
    with torch.inference_mode(), tempfile.TemporaryDirectory(dir=directory) as scratch:
        body = Path(scratch) / "payload.bin"
        cross = [model.get_learned_conditioning([""])] if args.mode == "decode" else None
        for source in sources:
            start = time.perf_counter()
            path = directory / f"streams/{source}.bin"
            if args.mode == "encode":
                reference = codec.SOURCES / f"{source}.png"
                with Image.open(reference) as source_image:
                    width, height = source_image.size
                    if width % 128 or height % 128:
                        raise ValueError("Expected Kodak dimensions divisible by 128")
                    reduced = source_image.convert("RGB").resize((width//2, height//2), Image.Resampling.BICUBIC)
                    data = np.asarray(reduced, dtype=np.uint8).copy()
                tensor = torch.from_numpy(data).permute(2,0,1)[None].float()/255
                model.apply_condition_compress(tensor, str(body), height//2, width//2)
                path.write_bytes(HEADER.pack(MAGIC,PROFILE,width,height) + body.read_bytes())
                row = dict(reference=reference.relative_to(codec.ROOT).as_posix(), reference_sha256=codec.sha(reference))
            else:
                blob = path.read_bytes()
                magic, profile, width, height = HEADER.unpack_from(blob)
                if magic != MAGIC or profile != PROFILE or min(width,height)<=0 or width%128 or height%128:
                    raise ValueError(f"Invalid RDEIC half-resolution header: {path}")
                body.write_bytes(blob[HEADER.size:])
                with body.open("rb") as handle:
                    _, shape = read_body(handle)
                    if handle.read(1) or tuple(shape) != (height//128,width//128):
                        raise ValueError(f"Invalid payload length or coded size: {path}")
                image = codec.decode(torch, model, body, height//2, width//2, cross, 231)
                if image.shape != (height//2, width//2, 3):
                    raise ValueError(f"Wrong half-resolution reconstruction: {image.shape}")
                output = directory / f"images/{source}.png"
                Image.fromarray(image).resize((width,height), Image.Resampling.BICUBIC).save(output)
                row = dict(image=output.relative_to(codec.ROOT).as_posix(), image_sha256=codec.sha(output))
            size = path.stat().st_size
            rows.append(dict(
                codec="RDEIC", setting="0.1-step2-half-bicubic", source=source, width=width, height=height,
                stream_bytes=size, bpp=size*8/(width*height), stream=path.relative_to(codec.ROOT).as_posix(),
                stream_sha256=codec.sha(path), coded_width=width//2, coded_height=height//2,
                payload_bytes=size-HEADER.size, header_bytes=HEADER.size, seconds=time.perf_counter()-start, **row,
            ))
            print(args.mode, source, size, flush=True)
    table = directory / f"{args.mode}.csv"
    with table.open("w",newline="",encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (directory/f"{args.mode}-receipt.json").write_text(json.dumps(dict(
        **receipt, pid=os.getpid(), rows=len(rows), table_sha256=codec.sha(table), seed_per_image=231,
    ),indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
