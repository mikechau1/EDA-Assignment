"""CLI entry point for genuine framework-agent execution."""
from pathlib import Path
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.agentic import run_all

if __name__ == "__main__":
    results = run_all(ROOT / "Part 2/artifacts")
    print(json.dumps(results, indent=2))
    if any(row["status"] != "completed" for row in results):
        raise SystemExit(2)
