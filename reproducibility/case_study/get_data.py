"""Download the PM2.5 file of the case study and check that it is the exact file used."""
import hashlib, sys, urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/marsgr6/r-scripts/a462dbb3142e6b215bf2f0393ffe056eacd39357/data/quito_pm25_wide.csv"
SHA256 = "88b6d6c8508d33b70387630b2fc1b5bd3e46f39c7ccbd8336d7ff76809a1da19"

def get(folder="."):
    path = Path(folder) / "quito_pm25_wide.csv"
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            path.write_bytes(response.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise SystemExit(f"{path} is not the file used in the paper.")
    return path

if __name__ == "__main__":
    print(get(*sys.argv[1:2]))
