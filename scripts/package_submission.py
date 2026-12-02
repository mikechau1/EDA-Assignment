"""Build a reviewable allowlisted upload bundle; local scripts/secrets never enter it."""
from pathlib import Path
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DIRECTORIES = ["Part 1", "Part 2", "src", "scripts", "docs"]
ROOT_FILES = ["README.md", "requirements.txt", ".gitignore", ".env.example", "data/manifest.json"]
EXCLUDED_PARTS = {"__pycache__", ".ipynb_checkpoints", ".jupyter", "walkthrough_scripts_LOCAL_ONLY"}
EXCLUDED_SUFFIXES = {".pyc", ".mp4", ".mov", ".wav", ".joblib", ".pkl", ".pickle"}


def submission_files():
    paths = [ROOT / f for f in ROOT_FILES if (ROOT / f).is_file()]
    for folder in DIRECTORIES:
        for path in (ROOT / folder).rglob("*"):
            relative = path.relative_to(ROOT)
            if not path.is_file() or set(relative.parts) & EXCLUDED_PARTS:
                continue
            if path.suffix.lower() in EXCLUDED_SUFFIXES or path.name.startswith(".env"):
                continue
            paths.append(path)
    return sorted(set(paths))


def main():
    destination = ROOT / "submission_bundle.zip"
    paths = submission_files()
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in paths:
            archive.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(destination) as archive:
        names = archive.namelist()
        assert not any("LOCAL_ONLY" in p or ".env.local" in p or ".venv" in p or p.endswith(".mp4") for p in names)
    print(json.dumps({"file": destination.name, "files": len(paths), "bytes": destination.stat().st_size,
                      "excludes": ["recording scripts", "videos", "credentials", "virtual environments", "raw data"]}, indent=2))


if __name__ == "__main__":
    main()
