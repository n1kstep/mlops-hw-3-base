import secrets
from pathlib import Path

path = Path(".env")
if not path.exists():
    path.touch(mode=0o600, exist_ok=False)
    path.write_text(Path(".env.example").read_text())
keys = {l.partition("=")[0] for l in path.read_text().splitlines()}
with path.open("a") as f:
    for key in ["DB_PASSWORD", "LAB_SECRET", "ALICE_TOKEN", "ANTON_TOKEN", "OLGA_TOKEN", "BORIS_TOKEN"]:
        if key not in keys:
            f.write(f"\n{key}={secrets.token_hex(24)}\n")
