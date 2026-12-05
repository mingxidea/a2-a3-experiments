"""用官方 TOPIQ 打一个画质分。图片路径可以是绝对路径或相对于当前目录的路径。"""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("nr", "fr"), default="nr")
    parser.add_argument("--image", type=Path, required=True, help="待评图")
    parser.add_argument("--reference", type=Path, help="FR 对应的对齐参考图")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="默认自动选 CUDA 或 CPU")
    args = parser.parse_args()
    if args.mode == "fr" and not args.reference:
        parser.error("FR 需要用 --reference 指定参考图")
    if args.mode == "nr" and args.reference:
        parser.error("NR 只使用 --image；如需评价图对，请选 --mode fr")
    for path in (args.image, args.reference):
        if path is not None and not path.expanduser().is_file():
            parser.error(f"找不到图片 {path}")

    from PIL import Image
    import pyiqa

    image = str(args.image.expanduser())
    reference = str(args.reference.expanduser()) if args.reference else None
    if reference:
        with Image.open(image) as target, Image.open(reference) as ref:
            if target.size != ref.size:
                parser.error(f"请使用尺寸相同且位置对齐的图对，当前为 {target.size} 和 {ref.size}")

    # 官方完整权重包含骨干网络。这个选项可省去额外的 ImageNet 权重下载。
    metric = pyiqa.create_metric(f"topiq_{args.mode}", device=args.device, backbone_pretrain=False)
    value = metric(image, reference) if reference else metric(image)
    print(f"TOPIQ-{args.mode.upper()}  {value.item():.6f}")


if __name__ == "__main__":
    main()
