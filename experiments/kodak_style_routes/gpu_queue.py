"""Serialize jobs on the remote GPU after the current route 1 run releases it."""
import argparse
import fcntl
from pathlib import Path
import subprocess
import time


def route1_running():
    for entry in Path('/proc').iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            args = (entry / 'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if any(arg.rsplit(b'/', 1)[-1] == b'route1.py' for arg in args):
            return True
    return False


def used_megabytes():
    rows = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
        text=True).splitlines()
    if len(rows) != 1:
        raise RuntimeError(f'Expected one GPU, got {len(rows)}')
    return int(rows[0].strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, default=Path('.gpu.lock'))
    parser.add_argument('--managed', action='store_true', help='All new submissions share this queue')
    parser.add_argument('--route1-marker', type=Path, default=Path('out/route1/kodim23/Vector.png'))
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == '--':
        command = command[1:]
    if not command:
        parser.error('Pass a command to run')
    print('waiting for GPU queue lock', flush=True)
    with args.lock.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        while True:
            occupied = used_megabytes()
            route1_done = args.managed or args.route1_marker.is_file() or not route1_running()
            if route1_done and occupied < 1024:
                break
            print(f'waiting for route1/GPU release ({occupied} MiB used)', flush=True)
            time.sleep(15)
        print(f'GPU acquired ({occupied} MiB used)', flush=True)
        return subprocess.call(command, pass_fds=(handle.fileno(),))


if __name__ == '__main__':
    raise SystemExit(main())
