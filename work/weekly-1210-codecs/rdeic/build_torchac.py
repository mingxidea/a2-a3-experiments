"""Build unmodified torchac C++ on a scratch path accepted by Windows Ninja."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
PACKAGE = HERE / "deps/torchac"
SOURCE = PACKAGE / "backend/torchac_backend.cpp"
BUILD = """
from pathlib import Path
import shutil
import sys
from torch.utils.cpp_extension import load
source, destination = map(Path, sys.argv[1:])
module = load("torchac_backend", [str(source)], build_directory=str(source.parent), verbose=True)
shutil.copyfile(module.__file__, destination)
"""


def install_import():
    path = PACKAGE / "torchac.py"
    text = path.read_text(encoding="utf-8")
    if "import torchac_backend" in text:
        return
    start = text.index("torchac_backend = load(")
    end = text.index("\n\n", start)
    original = text[start:end]
    fallback = "\n".join("  " + line for line in original.splitlines())
    path.write_text(text[:start] + "try:\n  import torchac_backend\nexcept ImportError:\n"
                    + fallback + text[end:], encoding="utf-8")


def main():
    with tempfile.TemporaryDirectory(prefix="rdeic-torchac-") as temp:
        scratch = Path(temp) / SOURCE.name
        shutil.copyfile(SOURCE, scratch)
        subprocess.run([sys.executable, "-c", BUILD, str(scratch),
                        str(HERE / "deps/torchac_backend.pyd")], check=True)
    install_import()


if __name__ == "__main__":
    main()
