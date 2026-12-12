"""Fetch public checkpoints with resumable range reads and payload validation."""
from pathlib import Path
import sys
import hashlib
import requests
from time import sleep

kind=sys.argv[1]
items={
    "base":("sd21.ckpt","https://huggingface.co/sd2-community/stable-diffusion-2-1-base/resolve/main/v2-1_512-ema-pruned.ckpt?download=true","88ecb782561455673c4b78d05093494b9c539fc6bfc08f3a9a4a0dd7b0b10f36"),
    "control":("rdeic_0.1_step2.ckpt","https://drive.usercontent.google.com/download?id=1KyN0bHFYJTAfgb6AAKNpEeAYAJvvFCjB&export=download&confirm=t",None)}
name,url,expected=items[kind]
dest=Path(__file__).resolve().parent/"weights"/name
part=dest.with_suffix(".partial")
for attempt in range(4):
    n=part.stat().st_size if part.exists() else 0
    try:
        with requests.get(url,headers={"Range":f"bytes={n}-"} if n else {},stream=True,timeout=(18,70)) as r:
            r.raise_for_status()
            if "text/html" in r.headers.get("Content-Type",""):
                raise ValueError("Received an HTML interstitial")
            append=bool(n and r.status_code==206)
            if append:
                assert r.headers["Content-Range"].startswith(f"bytes {n}-")
            with part.open("ab" if append else "wb") as f:
                for chunk in r.iter_content(2**20):
                    f.write(chunk)
        break
    except requests.RequestException:
        if attempt==3:
            raise
        sleep(1)
with part.open("rb") as f:
    assert f.read(2)==b"PK" and part.stat().st_size>250000000
    f.seek(0)
    digest=hashlib.file_digest(f,"sha256").hexdigest()
if expected:
    assert digest==expected
part.replace(dest)
print(name,dest.stat().st_size,digest)
