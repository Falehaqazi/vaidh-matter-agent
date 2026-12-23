"""Download the model file used for the results (about 3 GB) and check its sha256. Standard library only.

python get_model.py                 Gemma 4 E2B      -> models/gemma4-e2b.gguf
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REPO, TAG = "ai/gemma4", "e2b"
SHA = "740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8"
OUT = Path(__file__).parent / "models" / "gemma4-e2b.gguf"


def get(url, **headers):
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers))


def main():
    token = json.load(get(f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{REPO}:pull"))["token"]
    OUT.parent.mkdir(exist_ok=True)
    part, h, done = OUT.with_suffix(".part"), hashlib.sha256(), 0
    with get(f"https://registry-1.docker.io/v2/{REPO}/blobs/sha256:{SHA}", Authorization=f"Bearer {token}") as r, open(part, "wb") as f:
        size = int(r.headers["Content-Length"])
        while block := r.read(1 << 22):
            f.write(block)
            h.update(block)
            done += len(block)
            print(f"\r{done / 1e9:.2f} of {size / 1e9:.2f} GB", end="", file=sys.stderr)
    if h.hexdigest() != SHA:
        sys.exit("\nchecksum does not match, please run it again")
    part.replace(OUT)
    print(f"\nsaved {OUT}")


if __name__ == "__main__":
    main()
