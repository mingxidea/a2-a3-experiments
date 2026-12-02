"""Cloud demo: PYTHONPATH=<A2 code> python demo.py encode|receive."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import zlib

import numpy as np
from style_condition import phase2_packet as packet

HERE = Path(__file__).resolve().parent
A2 = Path("/root/cloud-storage/A2-kodak24")
RX = A2 / "received"
SOURCE = "kodim23"
STYLE = "Pixel"
sys.path.insert(0, str(A2))
import wire


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(work=HERE, source_id=SOURCE, style_id=STYLE):
    source = RX / "content" / f"{source_id}.vup"
    assert sha(source.read_bytes()) == json.loads(source.with_suffix(".json").read_bytes())["packet_sha256"]
    meta, vector, _ = packet.read_packet(source)
    assert meta["bits"] == 8
    expected = {}
    for bits in (4, 3):
        limit = 2 ** (bits - 1) - 1
        scale = float(np.abs(vector).max()) / limit or 1.0
        codes = np.rint(vector.astype(np.float64) / scale).clip(-limit, limit).astype(np.int8)
        header = packet.canonical_json(dict(meta, bits=bits, scale=scale))
        body = b"A3Z1" + struct.pack("<H", len(header)) + header + zlib.compress(codes.tobytes(), 9)
        stream = wire.frame(1, body + hashlib.sha256(body).digest())
        request = wire.frame(3, bytes([wire.STYLES.index(style_id)]))
        path = work / f"Q{bits}.installed.bin"
        path.write_bytes(stream + request)
        reconstruction = (codes.astype(np.float64) * scale).astype("<f4")
        expected[path.name] = sha(reconstruction.tobytes())
    (work / "sender-hashes.json").write_text(json.dumps(expected, indent=2))


def prepare_receiver(work=HERE, source_id=SOURCE, style_id=STYLE):
    manifest = json.loads((RX / "manifest.json").read_bytes())
    expected = json.loads((work / "sender-hashes.json").read_bytes())
    folder = work / "decoded"
    (folder / "content").mkdir(parents=True, exist_ok=True)
    (folder / "bank").mkdir(exist_ok=True)
    (folder / "style_prompts.json").write_bytes((RX / "style_prompts.json").read_bytes())
    sources, rates = [], []
    for bits in (4, 3):
        path = work / f"Q{bits}.installed.bin"
        (ct, content), (rt, req) = wire.unpack(path)
        assert (ct, rt) == (1, 3) and content[:4] == b"A3Z1" and len(req) == 1
        style = wire.STYLES[req[0]]
        assert style == style_id and hashlib.sha256(content[:-32]).digest() == content[-32:]
        end = 6 + struct.unpack_from("<H", content, 4)[0]
        meta = json.loads(content[6:end])
        codes = np.frombuffer(zlib.decompress(content[end:-32]), dtype=np.int8)
        assert len(codes) == meta["size"] and bits == meta["bits"]
        vector = (codes.astype(np.float64) * meta["scale"]).astype("<f4")
        assert sha(vector.tobytes()) == expected[path.name]
        key = f"{source_id}-Q{bits}"
        adapted = folder / "content" / f"{key}.vup"
        # FP32 is a receiver-local adapter for the unchanged A2 renderer.
        settings = {k: v for k, v in meta.items() if k not in ("size", "scale")}
        settings["bits"] = 32
        if adapted.exists():
            _, previous, _ = packet.read_packet(adapted)
            assert np.array_equal(previous, vector)
        else:
            packet.write_packet(adapted, vector, **settings)
        _, loaded, _ = packet.read_packet(adapted)
        assert np.array_equal(loaded, vector)
        adapted.with_suffix(".json").write_text(json.dumps(dict(source_id=key, style_id="No_Style",
            packet_sha256=sha(adapted.read_bytes()))))
        w, h = meta["source_width"], meta["source_height"]
        sources.append(dict(id=key, width=w, height=h, caption=meta["caption"]))
        bank = next(row for row in manifest["styles"] if row["id"] == style)
        style_bytes = (RX / bank["bank"]).read_bytes()
        assert sha(style_bytes) == bank["bank_sha256"]
        (folder / bank["bank"]).write_bytes(style_bytes)
        first = work / f"Q{bits}.first-use.bin"
        first.write_bytes(wire.frame(1, content) + wire.frame(2, style_bytes) + wire.frame(3, req))
        assert list(wire.unpack(first)) == [(1, content), (2, style_bytes), (3, req)]
        rates.append(dict(bits=bits, content_frame_bytes=len(wire.frame(1, content)),
            installed_bytes=path.stat().st_size, installed_bpp=8*path.stat().st_size/(w*h),
            first_use_bytes=first.stat().st_size, first_use_bpp=8*first.stat().st_size/(w*h),
            decoded_float32_sha256=expected[path.name], exact_round_trip=True))
    (folder / "manifest.json").write_text(json.dumps(dict(sources=sources, styles=[bank])))
    (work / "rates.json").write_text(json.dumps(rates, indent=2))
    return folder, sources, w, h


def render(folder, sources, w, h, styles, output):
    subprocess.run([sys.executable, str(A2 / "receiver.py"), "--input", str(folder),
        "--out", str(output), "--sources", *(row["id"] for row in sources),
        "--styles", *styles, "--width", str(w), "--height", str(h), "--native-cfg", "--cfg", "4",
        "--sigma", "1", "--steps", "30", "--content-gain", "1", "--style-gain", "1",
        "--style-text", "--controls", "none", "--seed", "42", "--resume"], check=True)


def receive():
    render(*prepare_receiver(), [STYLE], HERE / "out")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("encode", "receive"))
    action = parser.parse_args().action
    (encode if action == "encode" else receive)()
