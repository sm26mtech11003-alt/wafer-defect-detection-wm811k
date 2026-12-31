"""Re-assemble wm811k-wafer-map.zip from the parts in this folder and check it against checksums.json.

    python join_parts.py                               # writes wm811k-wafer-map.zip next to this file
    python join_parts.py --extract ../../code/data/raw # also extracts LSWMD.pkl into that folder

(Windows alternative: run join_parts.ps1, or in cmd:  copy /b wm811k-wafer-map.zip.001+...+wm811k-wafer-map.zip.007 wm811k-wafer-map.zip
 Linux / macOS:  cat wm811k-wafer-map.zip.0* > wm811k-wafer-map.zip)
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", default=None, help="folder to extract LSWMD.pkl into")
    args = ap.parse_args()
    info = json.loads((HERE / "checksums.json").read_text(encoding="utf-8"))
    out = HERE / info["original_file"]
    h = hashlib.sha256()
    with open(out, "wb") as f:
        for part in info["parts"]:
            data = (HERE / part["file"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != part["sha256"]:
                raise SystemExit(f"checksum mismatch in {part['file']} (download it again)")
            f.write(data)
            h.update(data)
    if h.hexdigest() != info["sha256"]:
        raise SystemExit("checksum of the joined zip does not match")
    print(f"OK: {out.name} ({out.stat().st_size:,} bytes), sha256 matches")
    if args.extract:
        dest = Path(args.extract)
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out) as z:
            z.extract("LSWMD.pkl", dest)  # the archive contains only this file
        print("extracted", dest / "LSWMD.pkl")


if __name__ == "__main__":
    main()
