"""SSH transport for style-condition cloud work (lead only). Mirrors aeic-repro/vaa/cloud3.py.

Private config: work/sc-cloud/connection.json {host, port, user, password|key, known_hosts}.
work/ is git-ignored; never print or copy the config.
"""
import argparse, json, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore", message=".*Blowfish.*")
import paramiko

CONFIG = Path(__file__).resolve().parents[1] / "work/sc-cloud/connection.json"


def connect():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    auth = {"password": cfg["password"]} if cfg.get("password") else {"key_filename": cfg["key"]}
    for attempt in range(3):
        c = paramiko.SSHClient()
        c.load_host_keys(cfg["known_hosts"])
        c.set_missing_host_key_policy(paramiko.RejectPolicy())
        try:
            c.connect(cfg["host"], port=cfg["port"], username=cfg["user"], **auth, timeout=30,
                      allow_agent=False, look_for_keys=False)
            c.get_transport().set_keepalive(30)
            return c
        except paramiko.SSHException as e:
            c.close()
            if "Error reading SSH protocol banner" not in str(e) or attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["exec", "put", "get"])
    p.add_argument("source"); p.add_argument("target", nargs="?")
    p.add_argument("--timeout", type=int, default=1800)
    a = p.parse_args()
    c = connect()
    try:
        if a.action == "exec":
            cmd = Path(a.source[1:]).read_text(encoding="utf-8") if a.source.startswith("@") else a.source
            _, out, err = c.exec_command(cmd, timeout=a.timeout)
            for line in out.channel.makefile("rb"):
                print(line.decode("utf-8", errors="replace"), end="", flush=True)
            print(err.read().decode(errors="replace"), end="")
            raise SystemExit(out.channel.recv_exit_status())
        with c.open_sftp() as s:
            if a.action == "put":
                s.put(a.source, a.target)
            else:
                Path(a.target).parent.mkdir(parents=True, exist_ok=True)
                s.get(a.source, a.target)
    finally:
        c.close()


if __name__ == "__main__":
    main()
