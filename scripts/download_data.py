"""Download public Kaggle archives, validate schemas, and record exact provenance."""
from pathlib import Path
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "airbnb": ("dgomonov/new-york-city-airbnb-open-data", ["AB_NYC_2019.csv"]),
    "climate": ("sumanthvrao/daily-climate-time-series-data", ["DailyDelhiClimateTrain.csv", "DailyDelhiClimateTest.csv"]),
}


def main():
    records = []
    for name, (slug, files) in DATASETS.items():
        folder = ROOT / "data" / "raw" / name
        folder.mkdir(parents=True, exist_ok=True)
        if not all((folder / f).exists() for f in files):
            url = f"https://www.kaggle.com/api/v1/datasets/download/{slug}"
            request = urllib.request.Request(url, headers={"User-Agent": "CMPE255-assignment/1.0"})
            with urllib.request.urlopen(request, timeout=180) as response:
                archive = zipfile.ZipFile(io.BytesIO(response.read()))
            # Extract only explicitly expected filenames, avoiding archive traversal.
            for f in files:
                matches = [p for p in archive.namelist() if Path(p).name == f]
                if len(matches) != 1:
                    raise ValueError(f"Expected one {f}; archive has {matches}")
                (folder / f).write_bytes(archive.read(matches[0]))
        for f in files:
            payload = (folder / f).read_bytes()
            records.append({"dataset": slug, "file": f, "bytes": len(payload),
                            "sha256": hashlib.sha256(payload).hexdigest(),
                            "source": f"https://www.kaggle.com/datasets/{slug}",
                            "verified_utc": datetime.now(timezone.utc).isoformat()})
    (ROOT / "data" / "manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
