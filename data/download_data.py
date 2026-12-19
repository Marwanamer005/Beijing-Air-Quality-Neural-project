"""Download the Beijing Multi-Site Air Quality data (UCI 501) into data/raw/.

    python data/download_data.py

Writes the 12 station files PRSA_Data_<Station>_20130301-20170228.csv to data/raw/.
"""
import io
import sys
import zipfile
from pathlib import Path

import requests

URL = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
RAW_DIR = Path(__file__).resolve().parent / "raw"
N_STATIONS = 12


def extract_csvs(zip_bytes, out_dir):
    """Copy every PRSA_Data_*.csv from a zip (also from a zip inside the zip) into out_dir. Returns the names."""
    names = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        for info in z.infolist():
            name = Path(info.filename).name
            if name.endswith(".zip"):
                names += extract_csvs(z.read(info), out_dir)
            elif name.startswith("PRSA_Data_") and name.endswith(".csv"):
                (out_dir / name).write_bytes(z.read(info))
                names.append(name)
    return names


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    have = sorted(RAW_DIR.glob("PRSA_Data_*.csv"))
    if len(have) == N_STATIONS:
        print(f"data/raw already has the {N_STATIONS} station files, nothing to do.")
        return 0
    print(f"Downloading {URL} ...")
    r = requests.get(URL, timeout=300)
    r.raise_for_status()
    names = extract_csvs(r.content, RAW_DIR)
    print(f"Saved {len(names)} files to {RAW_DIR}")
    if len(names) != N_STATIONS:
        print(f"Expected {N_STATIONS} station files. Download the zip by hand (see data/README.md).")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
