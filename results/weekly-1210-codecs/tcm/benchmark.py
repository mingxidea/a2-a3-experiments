"""Real LIC-TCM entropy coding, file-backed decoding and native Kodak24 metrics."""
import argparse
import csv
from fractions import Fraction
from hashlib import file_digest, sha256
import json
from pathlib import Path
from statistics import fmean
import struct
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "work/weekly-1210-codecs/tcm"
OUT = ROOT / "results/weekly-1210-codecs/tcm"
INPUT = ROOT / "experiments/kodak_style_routes/full24/input/sources"
REVISION = "6c6d7a364817a4c372bd210dbbcb175f9172caa0"
SOURCE_SHA256 = "766e1d08299cdb0aac20caeed77a2527c282bf89acb677ec72ab6fffe11a61ee"
CHECKPOINTS = {"0.0025": "9a3602a7fe9c904a11d206891cbd3a49be139293b015f91c1d7a064506f63f0d",
               "0.0035": "2bdb3abf37ae9c656d8e5cb4704f3c604221b748437272b63a98a2a9a8ce220d"}
RATES = {"0.0025": 25, "0.0035": 35}
HEADER = struct.Struct(">4sHIIII32sB")
RESAMPLED_HEADER = struct.Struct(">4sHIIIIII32sB")
LENGTH = struct.Struct(">I")
MAGIC = b"TCM1"


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def packet(rate, size, shape, checkpoint, streams, coded_size=None):
    if len(streams) != 2 or any(len(group) != 1 for group in streams):
        raise ValueError("LIC-TCM expects one single-image y string and one z string")
    values = [group[0] for group in streams]
    if coded_size is None:
        header = HEADER.pack(MAGIC, RATES[rate], *size, *shape, bytes.fromhex(checkpoint), len(values))
    else:
        header = RESAMPLED_HEADER.pack(b"TCM2", RATES[rate], *size, *coded_size, *shape,
                                       bytes.fromhex(checkpoint), len(values))
    return header + b"".join(LENGTH.pack(len(value)) for value in values) + b"".join(values)


def read_packet(path):
    blob = path.read_bytes()
    if blob.startswith(b"TCM2"):
        header = RESAMPLED_HEADER
        magic, code, w, h, cw, ch, zh, zw, checkpoint, count = header.unpack_from(blob)
    else:
        header = HEADER
        magic, code, w, h, zh, zw, checkpoint, count = header.unpack_from(blob)
        cw, ch = w,h
    if magic not in (MAGIC,b"TCM2") or count != 2 or not all((w,h,cw,ch,zh,zw)):
        raise ValueError(f"Unsupported packet header: {path}")
    rates = {value:key for key,value in RATES.items()}
    pos = header.size
    lengths = [LENGTH.unpack_from(blob, pos + LENGTH.size * i)[0] for i in range(count)]
    pos += LENGTH.size * count
    if not all(lengths) or len(blob) != pos + sum(lengths):
        raise ValueError(f"Invalid entropy string framing: {path}")
    strings = []
    for length in lengths:
        strings.append([blob[pos:pos+length]])
        pos += length
    return dict(rate=rates[code],size=(w,h),coded_size=(cw,ch),shape=(zh,zw),checkpoint=checkpoint.hex(),
                strings=strings,payload_bytes=sum(lengths),header_bytes=header.size+count*LENGTH.size,
                file_bytes=len(blob),sha256=sha256(blob).hexdigest(), y_bytes=lengths[0],z_bytes=lengths[1])


def model(rate, work, device):
    import compressai

    source = work / f"LIC_TCM-{REVISION}"
    if digest(source/"models/tcm.py") != SOURCE_SHA256:
        raise ValueError("LIC-TCM source file does not match the pinned official revision")
    sys.path.insert(0, str(source))
    from models import TCM

    compressai.set_entropy_coder("ans")
    path = work / f"{rate}.pth.tar"
    checkpoint = digest(path)
    if checkpoint != CHECKPOINTS[rate]:
        raise ValueError(f"Downloaded official checkpoint hash mismatch for {rate}")
    contents = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    state = {key.removeprefix("module."):value for key,value in contents["state_dict"].items()}
    codec = TCM(config=[2]*6,head_dim=[8,16,32,32,16,8],drop_path_rate=0.,N=64,M=320)
    codec.load_state_dict(state)
    codec = codec.eval().to(device)
    codec.update()
    return codec,checkpoint


def padding(w, h, small_input=False):
    # The frozen SwinBlock's <= window branch over-pads a latent dimension
    # of 8. A 256-pixel padded minimum keeps the original attention unchanged.
    minimum = 256 if small_input else 128
    right_total = max(minimum, (w+127)//128*128)-w
    bottom_total = max(minimum, (h+127)//128*128)-h
    return [right_total//2, right_total - right_total//2,
            bottom_total//2,bottom_total - bottom_total//2]


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sources(args):
    available = sorted(args.input.glob("kodim[0-9][0-9].png"))
    if [p.stem for p in available] != [f"kodim{i:02}" for i in range(1,25)]:
        raise ValueError("Expected the frozen Kodak24 source files")
    if args.source:
        return [path for path in available if path.stem == args.source]
    return available[:args.limit] if args.limit else available


def setting(rate, scale):
    return rate if scale is None else f"{rate}_s{scale.numerator}-{scale.denominator}"


def coded_size(size, scale):
    return size if scale is None else tuple(round(dimension*scale) for dimension in size)


@torch.inference_mode()
def encode(args, codec, checkpoint):
    from torchvision.transforms.functional import to_tensor

    folders = args.out / setting(args.rate,args.scale) / "streams"
    folders.mkdir(parents=True, exist_ok=True)
    rows = []
    for source in sources(args):
        with Image.open(source) as image:
            rgb = image.convert("RGB")
        w,h = rgb.size
        cw,ch = coded_size((w,h),args.scale)
        if args.scale is not None:
            rgb = rgb.resize((cw,ch),Image.Resampling.BICUBIC)
        padded = F.pad(to_tensor(rgb).unsqueeze(0).to(args.device), padding(cw,ch,args.scale is not None))
        sync(args.device)
        begin = perf_counter()
        coded = codec.compress(padded)
        sync(args.device)
        elapsed = perf_counter()-begin
        target = folders / (source.stem+".tcm")
        target.write_bytes(packet(args.rate,(w,h),coded["shape"],checkpoint,coded["strings"],
                                  (cw,ch) if args.scale is not None else None))
        restored = read_packet(target)
        assert restored["strings"] == coded["strings"]
        rows.append(dict(source=source.stem,source_sha256=digest(source),bitstream_sha256=restored["sha256"],
                         checkpoint_sha256=checkpoint,encode_seconds=elapsed))
        print(f"Encoded {source.stem} {restored['file_bytes']} B in {elapsed:.2f}s",flush=True)
    write_csv(folders.parent / "encoder.csv", rows)


@torch.inference_mode()
def decode(args, codec, checkpoint):
    base = args.out / setting(args.rate,args.scale)
    paths = sorted((base / "streams").glob("kodim*.tcm"))
    names = [f"kodim{i:02}" for i in range(1, (args.limit or 24) + 1)]
    if args.source:
        names = [args.source]
    if [path.stem for path in paths] != names:
        raise ValueError("Unexpected number of physical streams")
    folder = base / "decoded"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in paths:
        encoded = read_packet(path)
        w,h = encoded["size"]
        cw,ch = encoded["coded_size"]
        if encoded["rate"] != args.rate or encoded["checkpoint"] != checkpoint or (cw,ch) != coded_size((w,h),args.scale):
            raise ValueError(f"Packet requires another model/rate: {path}")
        pad = padding(cw,ch,args.scale is not None)
        if encoded["shape"] != ((ch+pad[2]+pad[3])//64,(cw+pad[0]+pad[1])//64):
            raise ValueError(f"Packet dimensions disagree: {path}")
        sync(args.device)
        begin = perf_counter()
        output = codec.decompress(encoded["strings"],encoded["shape"])["x_hat"]
        sync(args.device)
        elapsed = perf_counter()-begin
        decoded = F.pad(output,[-value for value in pad])
        if decoded.shape != (1,3,ch,cw) or not torch.isfinite(decoded).all():
            raise ValueError(f"Invalid decoded raster: {path}")
        raster = decoded.squeeze(0).permute(1,2,0).clamp(0,1).mul(255).round().byte().cpu().numpy()
        restored = Image.fromarray(raster,"RGB")
        if (cw,ch) != (w,h):
            restored = restored.resize((w,h),Image.Resampling.BICUBIC)
        image = folder / (path.stem+".png")
        restored.save(image)
        rows.append(dict(source=path.stem,w=w,h=h,coded_width=cw,coded_height=ch,bitstream_sha256=encoded["sha256"],
                         decoded_sha256=digest(image),decoded_rgb_sha256=sha256(restored.tobytes()).hexdigest(),
                         file_bytes=encoded["file_bytes"],file_bits=8*encoded["file_bytes"],
                         header_bytes=encoded["header_bytes"],payload_bytes=encoded["payload_bytes"],
                         y_bytes=encoded["y_bytes"],z_bytes=encoded["z_bytes"],decode_seconds=elapsed))
        print(f"Decoded {path.stem} in {elapsed:.2f}s",flush=True)
    write_csv(base / "decoder.csv",rows)


def metric_rows(args):
    from pytorch_msssim import ms_ssim
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    if args.rate:
        folders = [args.out / setting(args.rate,args.scale)]
    else:
        folders = [args.out / rate for rate in RATES]
        for directory in (args.out, *args.extra_out):
            folders.extend(sorted(path.parent for path in directory.glob("*_s*/decoder.csv")))
    settings = [folder.name for folder in folders]
    if len(settings) != len(set(settings)):
        raise ValueError("Duplicate LIC-TCM settings in results directories")
    all_rows = []
    for folder in folders:
        label = folder.name
        with (folder/"encoder.csv").open(newline="") as file:
            tx = {r["source"]:r for r in csv.DictReader(file)}
        with (folder/"decoder.csv").open(newline="") as file:
            rx = {r["source"]:r for r in csv.DictReader(file)}
        for ref in sources(args):
            source = ref.stem
            image = folder/"decoded"/(source+".png")
            stream = folder/"streams"/(source+".tcm")
            encoded = read_packet(stream)
            a,b = tx[source],rx[source]
            if a["source_sha256"] != digest(ref) or a["bitstream_sha256"] != b["bitstream_sha256"] or (
                    b["bitstream_sha256"] != digest(stream) or b["decoded_sha256"] != digest(image)):
                raise ValueError(f"Receipt hash binding failed for {source}")
            with Image.open(ref) as original, Image.open(image) as decoded:
                original = np.array(original.convert("RGB"))
                decoded = np.array(decoded.convert("RGB"))
            if sha256(decoded.tobytes()).hexdigest() != b["decoded_rgb_sha256"] or original.shape != decoded.shape:
                raise ValueError(f"Unexpected native output for {source}")
            h,w = original.shape[:2]
            def tensor(x):
                return torch.tensor(x).permute(2,0,1).unsqueeze(0).float()/255
            score = float(ms_ssim(tensor(original),tensor(decoded),data_range=1.))
            scale = label.split("_s")[1].replace("-","/") if "_s" in label else "1"
            all_rows.append(dict(codec="LIC-TCM-resampled" if "_s" in label else "LIC-TCM",
                                 setting=label,source=source,width=w,height=h,scale=scale,
                                 stream_bytes=encoded["file_bytes"],bpp=encoded["file_bytes"]*8/(w*h),
                                 stream_sha256=encoded["sha256"],
                                 image=image.resolve().relative_to(ROOT).as_posix(),
                                 reference=ref.resolve().relative_to(ROOT).as_posix(),
                                 stream=stream.resolve().relative_to(ROOT).as_posix(),
                                 image_sha256=b["decoded_sha256"],reference_sha256=a["source_sha256"],
                                 actual_bpp=encoded["file_bytes"]*8/(w*h),
                                 payload_bpp=encoded["payload_bytes"]*8/(w*h),
                                 psnr_db=float(peak_signal_noise_ratio(original,decoded,data_range=255)),
                                 ssim=float(structural_similarity(original,decoded,data_range=255,channel_axis=-1,
                                                                  gaussian_weights=True,use_sample_covariance=False)),
                                 ms_ssim=score,source_sha256=a["source_sha256"],checkpoint_sha256=a["checkpoint_sha256"],
                                 encode_seconds=a["encode_seconds"],
                                 **{key:value for key,value in b.items() if key not in ("source","w","h","coded_width","coded_height")},
                                 coded_width=encoded["coded_size"][0],coded_height=encoded["coded_size"][1]))
    publication = args.out/settings[0] if args.rate else args.out
    write_csv(publication/"per-image.csv",all_rows)
    summary = []
    for label in settings:
        subset = [r for r in all_rows if r["setting"]==label]
        keys = ("actual_bpp","payload_bpp","psnr_db","ssim","ms_ssim","encode_seconds","decode_seconds")
        summary.append(dict(codec=subset[0]["codec"],setting=label,n=len(subset),
                            min_bpp=min(r["bpp"] for r in subset),max_bpp=max(r["bpp"] for r in subset),
                            at_most_R015=sum(r["bpp"]<=.015 for r in subset),
                            at_most_R020=sum(r["bpp"]<=.020 for r in subset),
                            **{key:fmean(float(r[key]) for r in subset) for key in keys}))
    write_csv(publication/"summary.csv",summary)
    import compressai
    receipt = dict(rows=len(all_rows), settings=settings, official_revision=REVISION,
                   model_source_sha256=SOURCE_SHA256, checkpoint_sha256=CHECKPOINTS,
                   packet_header_bytes={"TCM1": HEADER.size+2*LENGTH.size,"TCM2":RESAMPLED_HEADER.size+2*LENGTH.size},
                   entropy_streams=["y","z"], torch=torch.__version__, compressai=compressai.__version__,
                   per_image_sha256=digest(publication/"per-image.csv"),summary_sha256=digest(publication/"summary.csv"))
    (publication/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("encode","decode","metrics"))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--rate",choices=RATES)
    parser.add_argument("--scale",type=Fraction,help="Fixed internal scale, e.g. 1/5")
    parser.add_argument("--input",type=Path,default=INPUT)
    parser.add_argument("--work",type=Path,default=WORK)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--extra-out",type=Path,default=[],action="append",
                        help="Additional decoded scale directory to include when aggregating metrics")
    parser.add_argument("--limit",type=int)
    parser.add_argument("--source",choices=[f"kodim{i:02}" for i in range(1,25)])
    args=parser.parse_args()
    if args.scale is not None and (args.rate is None or not 0 < args.scale < 1):
        parser.error("--scale requires --rate and must be in (0, 1)")
    if args.extra_out and (args.command != "metrics" or args.rate is not None):
        parser.error("--extra-out requires aggregate metrics without --rate")
    torch.set_num_threads(args.threads)
    if args.command == "metrics":
        metric_rows(args)
    else:
        if args.rate is None:
            parser.error("--rate is required when encoding or decoding")
        net, checkpoint = model(args.rate,args.work,args.device)
        (encode if args.command=="encode" else decode)(args,net,checkpoint)
