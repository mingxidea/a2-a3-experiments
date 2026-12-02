import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "minimal-demo"))
import demo


def main():
    for source, styles in json.loads((ROOT / "selection.json").read_bytes()).items():
        combined = ROOT / source / "receiver"
        all_banks = []
        for style in styles:
            work = ROOT / source / style
            work.mkdir(parents=True, exist_ok=True)
            demo.encode(work, source, style)
            folder, sources, w, h = demo.prepare_receiver(work, source, style)
            shutil.copytree(folder, combined, dirs_exist_ok=True)
            all_banks.extend(json.loads((folder / "manifest.json").read_bytes())["styles"])
        (combined / "manifest.json").write_text(json.dumps(dict(sources=sources, styles=all_banks)))
        demo.render(combined, sources, w, h, styles, ROOT / "out")


if __name__ == "__main__":
    main()
