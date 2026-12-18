import time
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

REV = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
MANIFEST = Path(__file__).with_suffix(".sha256")
FILES = {}
for line in MANIFEST.read_text().splitlines():
    checksum, filename = line.split()
    FILES[filename] = checksum

if __name__ == "__main__":
    Path(".cache").mkdir(exist_ok=True)
    for name, digest in FILES.items():
        dest = Path(".cache") / Path(name).name
        if dest.exists() and sha256(dest.read_bytes()).hexdigest() == digest:
            continue
        for attempt in range(3):
            try:
                with urlopen(
                    f"https://huggingface.co/Xenova/multilingual-e5-small/resolve/{REV}/{name}",
                    timeout=120,
                ) as r:
                    blob = r.read()
                if sha256(blob).hexdigest() != digest:
                    raise ValueError("model checksum")
                dest.write_bytes(blob)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2)
