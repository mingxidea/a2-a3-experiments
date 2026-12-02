"""Archive one completed output directory, keeping paths relative to the common output root."""
from pathlib import Path
import sys
import zipfile


def main():
    outputs = Path('out').resolve()
    folder = Path(sys.argv[1]).resolve()
    archive = Path(sys.argv[2])
    if not folder.is_relative_to(outputs) or folder == outputs or not folder.is_dir():
        raise ValueError(f'Invalid result directory {folder}')
    files = sorted(path for path in folder.rglob('*') if path.is_file())
    if not files:
        raise ValueError(f'Empty result directory {folder}')
    temporary = archive.with_suffix('.zip.part')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as target:
        for path in files:
            target.write(path, path.relative_to(outputs).as_posix())
    temporary.replace(archive)


if __name__ == '__main__':
    main()
